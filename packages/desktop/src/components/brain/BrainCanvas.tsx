import { useEffect, useRef, useState } from 'react';
import type { FC } from 'react';
import { Globe } from 'lucide-react';
import {
  BufferGeometry,
  Color,
  IcosahedronGeometry,
  InstancedBufferAttribute,
  InstancedMesh,
  MathUtils,
  Mesh,
  Object3D,
  PerspectiveCamera,
  Raycaster,
  Scene,
  ShaderMaterial,
  SphereGeometry,
  Vector2,
  Vector3,
  WebGLRenderer,
} from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

// Vendored from brain.three.js BrainCanvas; public/ is served at the app root.
const BRAIN_MODEL_URL = '/brain.glb';

const PARTICLE_COUNTS = [10_000, 100_000, 1_000_000] as const;
type ParticleCount = (typeof PARTICLE_COUNTS)[number];

const PALETTE = [
  new Color(0x7c3aed),
  new Color(0x22d3ee),
  new Color(0xa78bfa),
  new Color(0xf472b6),
];

/**
 * Area-weighted surface sampling: pick triangles proportional to their area,
 * then a uniform random point inside via barycentric coordinates. Returns
 * `count * 3` floats (xyz per sample).
 */
const sampleSurface = (geo: BufferGeometry, count: number): Float32Array => {
  const pos = geo.attributes.position;
  const index = geo.index;
  const triCount = index ? index.count / 3 : pos.count / 3;

  const cum = new Float64Array(triCount);
  const a = new Vector3();
  const ab = new Vector3();
  const ac = new Vector3();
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
  const va = new Vector3();
  const vb = new Vector3();
  const vc = new Vector3();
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
};

const VERTEX_SHADER = /* glsl */ `
  attribute float aRotation;
  attribute float aSize;
  attribute vec3 aColor;

  uniform vec3 uPointer;
  uniform float uHover;
  uniform float uTime;

  varying vec3 vColor;

  mat2 rotate(float angle) {
    float s = sin(angle);
    float c = cos(angle);
    return mat2(c, -s, s, c);
  }

  void main() {
    vec4 mvPosition = instanceMatrix * vec4(position, 1.0);

    float d = distance(uPointer, mvPosition.xyz);
    float c = smoothstep(0.45, 0.1, d);

    // gentle ambient pulse so the cloud feels alive without input
    float pulse = 0.5 + 0.5 * sin(uTime * 1.4 + aRotation * 12.566);

    float scale = aSize + c * 5.0 * uHover + pulse * 0.4 * uHover;
    vec3 pos = position;
    pos *= scale;
    pos.xz *= rotate(3.14159265 * c * aRotation + 3.14159265 * aRotation * 0.43);
    pos.xy *= rotate(3.14159265 * c * aRotation + 3.14159265 * aRotation * 0.71);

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

const HEAD_VERTEX_SHADER = /* glsl */ `
  varying vec3 vNormal;
  varying vec3 vView;

  void main() {
    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    vNormal = normalize(normalMatrix * normal);
    vView = normalize(-mvPosition.xyz);
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const HEAD_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColor;
  uniform float uTime;

  varying vec3 vNormal;
  varying vec3 vView;

  void main() {
    vec3 n = normalize(vNormal);
    vec3 v = normalize(vView);

    // glassy rim — bright at the silhouette, nearly invisible face-on
    float fres = pow(1.0 - abs(dot(n, v)), 2.4);

    // faint meridian/parallel grid so the sphere reads as a globe
    float meridians = abs(sin(atan(n.z, n.x) * 36.0));
    float parallels = abs(sin(n.y * 56.0));
    float grid =
      smoothstep(0.993, 1.0, max(meridians, parallels)) *
      (0.28 + 0.08 * sin(uTime * 1.5));

    float alpha = fres * 0.8 + grid + 0.03;
    vec3 col = mix(uColor, vec3(1.0), fres * 0.55);
    gl_FragColor = vec4(col, alpha);
  }
`;

interface BrainCanvasViewProps {
  className?: string;
  particleCount: ParticleCount;
  onCountChange: (count: ParticleCount) => void;
}

const ROTATE_STEP = Math.PI / 12; // 15° per click

const BrainCanvasView: FC<BrainCanvasViewProps> = ({
  className,
  particleCount,
  onCountChange,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [playing, setPlayingState] = useState(true);
  const [headOn, setHeadOnState] = useState(true);

  const rotateBy = useRef<(rad: number) => void>(() => {});
  const toggleSpin = useRef<() => void>(() => {});
  const toggleHead = useRef<() => void>(() => {});

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const reducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)'
    ).matches;

    const scene = new Scene();
    const camera = new PerspectiveCamera(75, 1, 0.1, 100);
    camera.position.set(0, 0, reducedMotion ? 2.3 : 1.2);

    const renderer = new WebGLRenderer({
      alpha: true,
      antialias: window.devicePixelRatio === 1,
    });
    renderer.setPixelRatio(Math.min(1.5, window.devicePixelRatio));
    container.appendChild(renderer.domElement);

    const raycaster = new Raycaster();
    const pointer = new Vector2();
    const cameraGoal = new Vector2();
    const pointerTarget = new Vector3();
    const pointerWorld = new Vector3();
    let hasHit = false;
    let hoverTarget = 0;
    let hoverCurrent = 0;
    let playing = !reducedMotion;
    let hot = false;
    const pressed = new Set<string>();
    let userYaw = 0;
    let userPitch = 0;
    let spin = 0;

    let brainMesh: Mesh | null = null;
    let points: InstancedMesh | null = null;
    let material: ShaderMaterial | null = null;
    let headMesh: Mesh | null = null;
    let headMaterial: ShaderMaterial | null = null;
    let headOn = true;

    const resize = () => {
      const { width, height } = container.getBoundingClientRect();
      if (width === 0 || height === 0) return;
      camera.aspect = width / height;
      camera.updateProjectionMatrix();
      renderer.setSize(width, height);
    };

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(container);
    resize();

    const onPointerMove = (e: PointerEvent) => {
      const rect = container.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
      const y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
      pointer.set(x, y);
      cameraGoal.set(x * 0.2, -y * 0.2);

      if (!brainMesh || !points) return;
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObject(brainMesh);
      hasHit = hits.length > 0;
      hoverTarget = hasHit ? 1 : 0;
      if (hasHit) {
        points.worldToLocal(pointerWorld.copy(hits[0].point));
        pointerTarget.copy(pointerWorld);
      }
      if (!playing && hot) frame();
    };

    window.addEventListener('pointermove', onPointerMove, { passive: true });
    window.addEventListener('pointerdown', onPointerMove, { passive: true });

    const ARROW_KEYS = new Set([
      'ArrowLeft',
      'ArrowRight',
      'ArrowUp',
      'ArrowDown',
    ]);
    const ARROW_YAW = 2.0; // rad/s
    const ARROW_PITCH = 1.4;

    let raf = 0;
    const clock = { t: 0, last: performance.now() };

    const frame = () => {
      const now = performance.now();
      const dt = Math.min(0.05, (now - clock.last) / 1000);
      clock.last = now;
      if (playing) {
        clock.t += dt;
        spin += dt * 0.15;
      }

      const yawInput =
        (pressed.has('ArrowRight') ? 1 : 0) -
        (pressed.has('ArrowLeft') ? 1 : 0);
      const pitchInput =
        (pressed.has('ArrowDown') ? 1 : 0) - (pressed.has('ArrowUp') ? 1 : 0);
      userYaw += yawInput * ARROW_YAW * dt;
      userPitch = MathUtils.clamp(
        userPitch + pitchInput * ARROW_PITCH * dt,
        -1.2,
        1.2
      );

      hoverCurrent += (hoverTarget - hoverCurrent) * Math.min(1, dt * 8);
      if (points && material) {
        material.uniforms.uPointer.value.lerp(
          pointerTarget,
          Math.min(1, dt * 10)
        );
        material.uniforms.uHover.value = hoverCurrent;
        material.uniforms.uTime.value = clock.t;
        points.rotation.set(userPitch, spin + userYaw, 0);
      }
      if (headMaterial) headMaterial.uniforms.uTime.value = clock.t;
      // keep the invisible raycast mesh and the head sphere in sync so
      // hover hit-testing and the globe grid stay aligned with the brain
      const rot = points ? points.rotation : brainMesh?.rotation;
      if (brainMesh && rot) brainMesh.rotation.copy(rot);
      if (headMesh && rot) headMesh.rotation.copy(rot);

      const ease = Math.min(1, dt * 4);
      camera.position.x += (cameraGoal.x - camera.position.x) * ease;
      camera.position.y += (-cameraGoal.y - camera.position.y) * ease;
      camera.lookAt(0, 0, 0);

      renderer.render(scene, camera);
    };

    const animate = () => {
      raf = requestAnimationFrame(animate);
      frame();
    };

    const ensureLoop = () => {
      if (raf !== 0 || !playing) return;
      clock.last = performance.now();
      raf = requestAnimationFrame(animate);
    };

    const halt = () => {
      if (raf !== 0) {
        cancelAnimationFrame(raf);
        raf = 0;
      }
      frame();
    };

    const setPlaying = (next: boolean) => {
      playing = next;
      setPlayingState(next);
      if (playing) ensureLoop();
      else halt();
    };

    rotateBy.current = (rad: number) => {
      userYaw += rad;
      if (!playing) frame();
    };
    toggleSpin.current = () => setPlaying(!playing);

    const setHead = (next: boolean) => {
      headOn = next;
      if (headMesh) headMesh.visible = next;
      setHeadOnState(next);
      if (!playing) frame();
    };
    toggleHead.current = () => setHead(!headOn);

    const onKeyDown = (e: KeyboardEvent) => {
      if (!hot) return;
      if (e.code === 'Space') {
        if (e.repeat) return;
        e.preventDefault();
        setPlaying(!playing);
        return;
      }
      if (e.key === 'h' || e.key === 'H') {
        e.preventDefault();
        setHead(!headOn);
        return;
      }
      if (ARROW_KEYS.has(e.key)) {
        e.preventDefault();
        pressed.add(e.key);
        if (!playing) frame();
      }
    };

    const onKeyUp = (e: KeyboardEvent) => {
      pressed.delete(e.key);
      if (hot && !playing && ARROW_KEYS.has(e.key)) frame();
    };

    const onHotEnter = () => {
      hot = true;
    };
    const onHotLeave = () => {
      hot = false;
      pressed.clear();
    };
    const onWindowBlur = () => {
      hot = false;
      pressed.clear();
    };

    container.addEventListener('pointerenter', onHotEnter);
    container.addEventListener('pointerleave', onHotLeave);
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', onWindowBlur);
    setPlayingState(playing);

    new GLTFLoader().load(
      BRAIN_MODEL_URL,
      (gltf) => {
        const source = gltf.scene.children[0] as Mesh;
        brainMesh = source;
        source.visible = false; // raycast target only; points render instead
        scene.add(source);

        const geo = source.geometry as BufferGeometry;

        // translucent "cranium" sphere enclosing the brain
        geo.computeBoundingSphere();
        const bounds = geo.boundingSphere;
        if (bounds) {
          headMaterial = new ShaderMaterial({
            vertexShader: HEAD_VERTEX_SHADER,
            fragmentShader: HEAD_FRAGMENT_SHADER,
            uniforms: {
              uColor: { value: PALETTE[0].clone() },
              uTime: { value: 0 },
            },
            transparent: true,
            depthWrite: false,
          });
          // bake the brain's center offset into the geometry so the sphere
          // rotates around the same scene-origin pivot as the particles
          const headGeo = new SphereGeometry(bounds.radius * 1.04, 96, 64);
          headGeo.translate(bounds.center.x, bounds.center.y, bounds.center.z);
          headMesh = new Mesh(headGeo, headMaterial);
          headMesh.visible = headOn;
          headMesh.renderOrder = 2;
          scene.add(headMesh);
        }

        const samples = sampleSurface(geo, particleCount);
        const count = particleCount;

        material = new ShaderMaterial({
          vertexShader: VERTEX_SHADER,
          fragmentShader: FRAGMENT_SHADER,
          uniforms: {
            uPointer: { value: new Vector3(0, 0, 0) },
            uHover: { value: 0 },
            uTime: { value: 0 },
          },
        });

        // detail-0 icosahedron: 12 verts — cheap enough for 100k instances
        // and reads as a round particle at this size.
        const particle = new IcosahedronGeometry(0.002, 0);
        const rotationAttr = new InstancedBufferAttribute(
          new Float32Array(count),
          1
        );
        const sizeAttr = new InstancedBufferAttribute(
          new Float32Array(count),
          1
        );
        const colorAttr = new InstancedBufferAttribute(
          new Float32Array(count * 3),
          3
        );
        particle.setAttribute('aRotation', rotationAttr);
        particle.setAttribute('aSize', sizeAttr);
        particle.setAttribute('aColor', colorAttr);

        points = new InstancedMesh(particle, material, count);
        const dummy = new Object3D();

        for (let i = 0; i < count; i++) {
          dummy.position.set(
            samples[i * 3],
            samples[i * 3 + 1],
            samples[i * 3 + 2]
          );
          dummy.updateMatrix();
          points.setMatrixAt(i, dummy.matrix);
          rotationAttr.setX(i, MathUtils.randFloat(-1, 1));
          sizeAttr.setX(i, MathUtils.randFloat(0.15, 1.5));
          const c = PALETTE[MathUtils.randInt(0, PALETTE.length - 1)];
          colorAttr.setXYZ(i, c.r, c.g, c.b);
        }
        rotationAttr.needsUpdate = true;
        sizeAttr.needsUpdate = true;
        colorAttr.needsUpdate = true;
        points.instanceMatrix.needsUpdate = true;

        scene.add(points);
        if (playing) {
          ensureLoop();
        } else {
          frame();
        }
      },
      undefined,
      () => {
        // model failed to load — leave the canvas empty rather than crash
      }
    );

    return () => {
      cancelAnimationFrame(raf);
      resizeObserver.disconnect();
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerdown', onPointerMove);
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', onWindowBlur);
      container.removeEventListener('pointerenter', onHotEnter);
      container.removeEventListener('pointerleave', onHotLeave);
      scene.traverse((obj) => {
        if (obj instanceof Mesh) {
          obj.geometry?.dispose();
          const mats = Array.isArray(obj.material)
            ? obj.material
            : [obj.material];
          mats.forEach((mt) => mt?.dispose());
        }
      });
      renderer.dispose();
      renderer.domElement.remove();
    };
    // particleCount is a dep for lint correctness; the parent remounts this
    // view via `key={particleCount}`, so the effect still runs once per count.
  }, [particleCount]);

  return (
    <div ref={containerRef} className={className}>
      <div
        className="border-base-300 bg-base-100/80 absolute right-3 bottom-3 z-10 flex gap-1 rounded-full border p-1 shadow-sm backdrop-blur"
        role="group"
        aria-label="Brain controls">
        {PARTICLE_COUNTS.map((n) => (
          <button
            key={n}
            type="button"
            aria-pressed={particleCount === n}
            title={`${n.toLocaleString()} particles`}
            onClick={() => onCountChange(n)}
            className={`btn btn-ghost btn-sm ${particleCount === n ? 'btn-active' : ''}`}>
            {n >= 1_000_000 ? '1M' : `${n / 1000}k`}
          </button>
        ))}
        <button
          type="button"
          aria-label="Rotate left"
          title="Rotate left (←)"
          onClick={() => rotateBy.current(-ROTATE_STEP)}
          className="btn btn-ghost btn-sm btn-circle">
          ⟲
        </button>
        <button
          type="button"
          aria-label={playing ? 'Pause spin' : 'Resume spin'}
          title="Pause / resume spin (Space)"
          onClick={() => toggleSpin.current()}
          className="btn btn-ghost btn-sm btn-circle">
          {playing ? '⏸' : '▶'}
        </button>
        <button
          type="button"
          aria-label="Rotate right"
          title="Rotate right (→)"
          onClick={() => rotateBy.current(ROTATE_STEP)}
          className="btn btn-ghost btn-sm btn-circle">
          ⟳
        </button>
        <button
          type="button"
          aria-pressed={headOn}
          aria-label={headOn ? 'Hide head sphere' : 'Show head sphere'}
          title={headOn ? 'Hide head sphere (H)' : 'Show head sphere (H)'}
          onClick={() => toggleHead.current()}
          className={`btn btn-ghost btn-sm btn-circle ${headOn ? 'btn-active' : ''}`}>
          <Globe className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
};

const BrainCanvas: FC<{ className?: string }> = ({ className }) => {
  // 10k default: the desktop window is smaller than the landing hero, and
  // 100k instances stall headless SwiftShader e2e.
  const [particleCount, setParticleCount] = useState<ParticleCount>(10_000);
  return (
    <BrainCanvasView
      key={particleCount}
      className={className}
      particleCount={particleCount}
      onCountChange={setParticleCount}
    />
  );
};

export default BrainCanvas;
