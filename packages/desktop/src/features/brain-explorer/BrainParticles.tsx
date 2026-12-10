import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { useFrame } from '@react-three/fiber';

const BRAIN_MODEL_URL = '/brain.glb';
// Sparse glitter reads as a particle brain at desktop viewing distance and
// stays cheap under headless SwiftShader e2e.
const COUNT = 10_000;
// Sized so dots read at desktop viewing distance (~3–8 px); the fitted brain
// spans ~0.2 m inside the head ellipsoid.
const PARTICLE_RADIUS = 0.0008;

// Fit brain.glb (unit-scale, y-up, z-front glTF) into head space:
// head = (glb.x, glb.z, glb.y) → scene = (x, z, -y) = (glb.x, glb.y, -glb.z).
const SCALE = 0.16;
const CENTER = new THREE.Vector3(0, 0.02, 0); // OrbitControls target

const PALETTE = [
  new THREE.Color(0x7c3aed),
  new THREE.Color(0x22d3ee),
  new THREE.Color(0xa78bfa),
  new THREE.Color(0xf472b6),
];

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

/** Area-weighted surface sampling (same algorithm as BrainCanvas). */
function sampleSurface(geo: THREE.BufferGeometry, count: number): Float32Array {
  const pos = geo.attributes.position;
  const index = geo.index;
  const triCount = index ? index.count / 3 : pos.count / 3;

  const cum = new Float64Array(triCount);
  const a = new THREE.Vector3();
  const ab = new THREE.Vector3();
  const ac = new THREE.Vector3();
  let total = 0;
  for (let t = 0; t < triCount; t++) {
    a.fromBufferAttribute(pos, index ? index.getX(t * 3) : t * 3);
    ab.fromBufferAttribute(pos, index ? index.getX(t * 3 + 1) : t * 3 + 1).sub(
      a
    );
    ac.fromBufferAttribute(pos, index ? index.getX(t * 3 + 2) : t * 3 + 2).sub(
      a
    );
    total += ab.cross(ac).length() * 0.5;
    cum[t] = total;
  }

  const corner = (t: number, k: number): number =>
    index ? index.getX(t * 3 + k) : t * 3 + k;

  const out = new Float32Array(count * 3);
  const va = new THREE.Vector3();
  const vb = new THREE.Vector3();
  const vc = new THREE.Vector3();
  for (let i = 0; i < count; i++) {
    const r = Math.random() * total;
    let lo = 0;
    let hi = triCount - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (cum[mid] <= r) lo = mid;
      else hi = mid - 1;
    }
    const t = lo;
    va.fromBufferAttribute(pos, corner(t, 0));
    vb.fromBufferAttribute(pos, corner(t, 1));
    vc.fromBufferAttribute(pos, corner(t, 2));
    let u = Math.random();
    let v = Math.random();
    if (u + v > 1) {
      u = 1 - u;
      v = 1 - v;
    }
    out[i * 3] = va.x + u * (vb.x - va.x) + v * (vc.x - va.x);
    out[i * 3 + 1] = va.y + u * (vb.y - va.y) + v * (vc.y - va.y);
    out[i * 3 + 2] = va.z + u * (vb.z - va.z) + v * (vc.z - va.z);
  }
  return out;
}

export function BrainParticles() {
  const meshRef = useRef<THREE.InstancedMesh>(null);
  const [sampled, setSampled] = useState<Sampled | null>(null);

  useEffect(() => {
    let cancelled = false;
    try {
      new GLTFLoader().load(
        BRAIN_MODEL_URL,
        (gltf) => {
          if (cancelled) return;
          const source = gltf.scene.children[0] as THREE.Mesh;
          const geo = source.geometry as THREE.BufferGeometry;
          geo.computeBoundingBox();
          const bb = geo.boundingBox!;
          const c = bb.getCenter(new THREE.Vector3());

          const raw = sampleSurface(geo, COUNT);
          const positions = new Float32Array(COUNT * 3);
          const colors = new Float32Array(COUNT * 3);
          const rotations = new Float32Array(COUNT);
          const sizes = new Float32Array(COUNT);
          const col = new THREE.Color();
          for (let i = 0; i < COUNT; i++) {
            const gx = (raw[i * 3] - c.x) * SCALE;
            const gy = (raw[i * 3 + 1] - c.y) * SCALE;
            const gz = (raw[i * 3 + 2] - c.z) * SCALE;
            // glTF (y-up, z-front) → head → scene: (x, y, -z)
            positions[i * 3] = CENTER.x + gx;
            positions[i * 3 + 1] = CENTER.y + gy;
            positions[i * 3 + 2] = CENTER.z - gz;
            col.copy(PALETTE[Math.floor(Math.random() * PALETTE.length)]);
            colors[i * 3] = col.r;
            colors[i * 3 + 1] = col.g;
            colors[i * 3 + 2] = col.b;
            rotations[i] = Math.random() * 2 - 1;
            sizes[i] = 0.4 + Math.random();
          }
          setSampled({ positions, colors, rotations, sizes });
        },
        undefined,
        () => {
          // model failed to load — leave the scene without particles
        }
      );
    } catch {
      // GLTFLoader unavailable (e.g. jsdom tests) — no particles
    }
    return () => {
      cancelled = true;
    };
  }, []);

  const geometry = useMemo(() => {
    if (!sampled) return null;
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
    if (!(mesh instanceof THREE.InstancedMesh) || !sampled) return;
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

  useEffect(
    () => () => {
      geometry?.dispose();
      material.dispose();
    },
    [geometry, material]
  );

  if (!sampled || !geometry) return null;

  return (
    // decorative mesh — spun 180° so its face points into the scene
    <group rotation={[0, Math.PI, 0]}>
      <instancedMesh
        ref={meshRef}
        args={[undefined, undefined, COUNT]}
        geometry={geometry}
        material={material}
        frustumCulled={false}
      />
    </group>
  );
}
