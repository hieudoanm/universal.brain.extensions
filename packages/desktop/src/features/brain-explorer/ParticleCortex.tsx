import { useLayoutEffect, useMemo, useRef } from 'react';
import * as THREE from 'three';
import { useFrame } from '@react-three/fiber';
import type { SurfaceData } from '../../types';

const COUNT = 40_000;
const PARTICLE_RADIUS = 0.0011;

const HEMI_COLORS = {
  left: new THREE.Color('#8ab4f8'),
  right: new THREE.Color('#6ee7b7'),
};

const VERTEX_SHADER = /* glsl */ `
  attribute float aRotation;
  attribute float aSize;
  attribute vec3 aColor;

  uniform float uTime;

  varying vec3 vColor;

  void main() {
    vec4 mvPosition = instanceMatrix * vec4(position, 1.0);
    float pulse = 0.8 + 0.2 * sin(uTime * 1.3 + aRotation * 6.2831);
    float ang = uTime * 0.25 + aRotation * 6.2831;
    float c = cos(ang);
    float s = sin(ang);
    vec3 pos = position * aSize * pulse;
    pos.xy = mat2(c, -s, s, c) * pos.xy;
    mvPosition = instanceMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * modelViewMatrix * mvPosition;
    vColor = aColor;
  }
`;

const FRAGMENT_SHADER = /* glsl */ `
  varying vec3 vColor;

  void main() {
    gl_FragColor = vec4(vColor, 1.0);
  }
`;

interface Sampled {
  positions: Float32Array;
  colors: Float32Array;
  rotations: Float32Array;
  sizes: Float32Array;
}

const EMPTY: Sampled = {
  positions: new Float32Array(0),
  colors: new Float32Array(0),
  rotations: new Float32Array(0),
  sizes: new Float32Array(0),
};

/**
 * Area-weighted sampling of the inflated fsaverage surfaces, emitted directly
 * in scene space — the same (x, z, -y) head→scene mapping as the sensor
 * points, so particles and sensors share the MNE head frame by construction.
 */
function sampleCortex(surfaces: SurfaceData): Sampled {
  const keys = Object.keys(surfaces.surfaces).filter((k) =>
    k.startsWith('infl_')
  );
  const useKeys = keys.length ? keys : Object.keys(surfaces.surfaces);

  // Concatenate vertices (scene coords + per-vertex hemisphere colour) and
  // faces into flat arrays so all hemispheres sample from one CDF.
  const pos: number[] = [];
  const col: number[] = [];
  const faces: number[] = [];
  const cum: number[] = [];
  const tmp = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const ac = new THREE.Vector3();
  let total = 0;

  for (const key of useKeys) {
    const mesh = surfaces.surfaces[key];
    if (!mesh) continue;
    const hemi = key.endsWith('left') ? HEMI_COLORS.left : HEMI_COLORS.right;
    const base = pos.length / 3;
    const jitter = () => 0.92 + Math.random() * 0.16;
    for (const v of mesh.vertices) {
      pos.push(v[0], v[2], -v[1]);
      col.push(hemi.r * jitter(), hemi.g * jitter(), hemi.b * jitter());
    }
    for (const f of mesh.faces)
      faces.push(f[0] + base, f[1] + base, f[2] + base);
    // cumulative triangle areas for this surface's new faces
    const start = faces.length - mesh.faces.length * 3;
    for (let i = start; i < faces.length; i += 3) {
      const a = faces[i];
      const b = faces[i + 1];
      const c = faces[i + 2];
      tmp.set(pos[a * 3], pos[a * 3 + 1], pos[a * 3 + 2]);
      ab.set(
        pos[b * 3] - tmp.x,
        pos[b * 3 + 1] - tmp.y,
        pos[b * 3 + 2] - tmp.z
      );
      ac.set(
        pos[c * 3] - tmp.x,
        pos[c * 3 + 1] - tmp.y,
        pos[c * 3 + 2] - tmp.z
      );
      total += ab.cross(ac).length() * 0.5;
      cum.push(total);
    }
  }

  if (!faces.length) return EMPTY;

  const positions = new Float32Array(COUNT * 3);
  const colors = new Float32Array(COUNT * 3);
  const rotations = new Float32Array(COUNT);
  const sizes = new Float32Array(COUNT);
  const va = new THREE.Vector3();
  const vb = new THREE.Vector3();
  const vc = new THREE.Vector3();

  for (let i = 0; i < COUNT; i++) {
    const r = Math.random() * (total || 1);
    let lo = 0;
    let hi = cum.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (cum[mid] <= r) lo = mid;
      else hi = mid - 1;
    }
    const t = lo * 3;
    const ia = faces[t];
    const ib = faces[t + 1];
    const ic = faces[t + 2];
    va.set(pos[ia * 3], pos[ia * 3 + 1], pos[ia * 3 + 2]);
    vb.set(pos[ib * 3], pos[ib * 3 + 1], pos[ib * 3 + 2]);
    vc.set(pos[ic * 3], pos[ic * 3 + 1], pos[ic * 3 + 2]);
    let u = Math.random();
    let v = Math.random();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    positions[i * 3] = va.x + u * (vb.x - va.x) + v * (vc.x - va.x);
    positions[i * 3 + 1] = va.y + u * (vb.y - va.y) + v * (vc.y - va.y);
    positions[i * 3 + 2] = va.z + u * (vb.z - va.z) + v * (vc.z - va.z);
    for (let k = 0; k < 3; k++) {
      colors[i * 3 + k] =
        col[ia * 3 + k] +
        u * (col[ib * 3 + k] - col[ia * 3 + k]) +
        v * (col[ic * 3 + k] - col[ia * 3 + k]);
    }
    rotations[i] = Math.random() * 2 - 1;
    sizes[i] = 0.4 + Math.random() * 1.0;
  }

  return { positions, colors, rotations, sizes };
}

export function ParticleCortex({ surfaces }: { surfaces: SurfaceData }) {
  const meshRef = useRef<THREE.InstancedMesh>(null);

  const sampled = useMemo(() => sampleCortex(surfaces), [surfaces]);

  const geometry = useMemo(() => {
    const g = new THREE.IcosahedronGeometry(PARTICLE_RADIUS, 0);
    g.setAttribute(
      'aRotation',
      new THREE.InstancedBufferAttribute(sampled.rotations, 1)
    );
    g.setAttribute(
      'aSize',
      new THREE.InstancedBufferAttribute(sampled.sizes, 1)
    );
    g.setAttribute(
      'aColor',
      new THREE.InstancedBufferAttribute(sampled.colors, 3)
    );
    return g;
  }, [sampled]);

  const material = useMemo(
    () =>
      new THREE.ShaderMaterial({
        vertexShader: VERTEX_SHADER,
        fragmentShader: FRAGMENT_SHADER,
        uniforms: { uTime: { value: 0 } },
      }),
    []
  );

  useLayoutEffect(() => {
    const mesh = meshRef.current;
    if (!(mesh instanceof THREE.InstancedMesh) || !sampled.positions.length)
      return;
    const dummy = new THREE.Object3D();
    const p = sampled.positions;
    for (let i = 0; i < COUNT; i++) {
      dummy.position.set(p[i * 3], p[i * 3 + 1], p[i * 3 + 2]);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
    }
    mesh.instanceMatrix.needsUpdate = true;
  }, [sampled]);

  useFrame((state) => {
    material.uniforms.uTime.value = state.clock.elapsedTime;
  });

  useLayoutEffect(
    () => () => {
      geometry.dispose();
      material.dispose();
    },
    [geometry, material]
  );

  if (sampled === EMPTY) return null;

  return (
    <instancedMesh
      ref={meshRef}
      args={[undefined, undefined, COUNT]}
      geometry={geometry}
      material={material}
      frustumCulled={false}
    />
  );
}
