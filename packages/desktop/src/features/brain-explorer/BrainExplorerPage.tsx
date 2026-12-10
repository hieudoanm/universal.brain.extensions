import { Suspense, useEffect, useMemo, useState } from 'react';
import BrainCanvas from '../../components/brain/BrainCanvas';
import { BrainParticles } from './BrainParticles';
import { Canvas } from '@react-three/fiber';
import { OrbitControls } from '@react-three/drei';
import * as THREE from 'three';
import { engineCall } from '../../services/backend';
import { useDatasetStore } from '../../stores/datasetStore';
import { useProjectStore } from '../../stores/projectStore';
import type { SensorChannel, SensorData, SurfaceData } from '../../types';

// FIFF channel kinds (MNE constants)
const KIND_MEG = 1;
const KIND_EEG = 2;
const KIND_STIM = 3;
const KIND_EOG = 4;
const KIND_ECG = 5;
const KIND_EMG = 6;
const KIND_REF_MEG = 301;

function kindColor(kind: number): string {
  switch (kind) {
    case KIND_MEG:
    case KIND_REF_MEG:
      return '#8ab4f8';
    case KIND_EEG:
      return '#6ee7b7';
    case KIND_STIM:
      return '#fbbf24';
    case KIND_EOG:
    case KIND_ECG:
    case KIND_EMG:
      return '#f472b6';
    default:
      return '#9a9a9a';
  }
}

const KIND_LABELS: Record<number, string> = {
  [KIND_MEG]: 'MEG',
  [KIND_REF_MEG]: 'Ref MEG',
  [KIND_EEG]: 'EEG',
  [KIND_STIM]: 'Stim',
  [KIND_EOG]: 'EOG',
  [KIND_ECG]: 'ECG',
  [KIND_EMG]: 'EMG',
};

function SensorLegend({ sensors }: { sensors: SensorData }) {
  const kinds = useMemo(() => {
    const counts = new Map<number, number>();
    let bad = 0;
    for (const c of sensors.channels) {
      counts.set(c.kind, (counts.get(c.kind) ?? 0) + 1);
      if (c.bad) bad++;
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [sensors]);
  const badCount = sensors.channels.filter((c) => c.bad).length;

  return (
    <div className="border-base-300 bg-base-200/90 rounded-box absolute top-3 right-3 z-10 border px-3 py-2 text-[11px] backdrop-blur">
      <div className="text-base-content/50 mb-1 font-medium tracking-wide uppercase">
        Sensors
      </div>
      {kinds.map(([kind, n]) => (
        <div key={kind} className="flex items-center gap-2 py-0.5">
          <span
            className="inline-block h-2 w-2 rounded-full"
            style={{ background: kindColor(kind) }}
          />
          <span className="text-base-content/80 w-14">
            {KIND_LABELS[kind] ?? `kind ${kind}`}
          </span>
          <span className="text-base-content/45 tabular-nums">{n}</span>
        </div>
      ))}
      {badCount > 0 && (
        <div className="flex items-center gap-2 py-0.5">
          <span className="bg-error inline-block h-2 w-2 rounded-full" />
          <span className="text-base-content/80 w-14">Bad</span>
          <span className="text-base-content/45 tabular-nums">{badCount}</span>
        </div>
      )}
      <div className="text-base-content/40 mt-1.5 border-t border-current/10 pt-1">
        {sensors.coordinate_frame} coords · {sensors.unit}
      </div>
    </div>
  );
}

export function BrainExplorerPage() {
  const project = useProjectStore((s) => s.current);
  const recordings = useDatasetStore((s) => s.recordings);
  const refreshRecordings = useDatasetStore((s) => s.refresh);
  const [path, setPath] = useState('');
  const [sensors, setSensors] = useState<SensorData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  // Brain (particle GLB) and cortex (fsaverage5 surfaces) are mutually
  // exclusive views of the same head volume — never rendered together.
  const [surfaceView, setSurfaceView] = useState<'brain' | 'cortex'>('brain');
  const [surfaces, setSurfaces] = useState<SurfaceData | null>(null);
  const [surfLoading, setSurfLoading] = useState(false);
  const [view, setView] = useState<'sensors' | 'particles'>('particles');

  useEffect(() => {
    void refreshRecordings();
  }, [project?.id, refreshRecordings]);

  useEffect(() => {
    if (recordings.length && !path) setPath(recordings[0].path);
  }, [recordings, path]);

  useEffect(() => {
    if (!path) return;
    setLoading(true);
    setError(null);
    engineCall<SensorData>('brain.sensors', { path })
      .then(setSensors)
      .catch((e) => setError(String(e)))
      .finally(() => setLoading(false));
  }, [path]);

  // fsaverage atlas is recording-independent — fetch once on first cortex
  // selection, then cached.
  useEffect(() => {
    if (surfaceView !== 'cortex' || surfaces || surfLoading) return;
    setSurfLoading(true);
    engineCall<SurfaceData>('brain.surfaces', { mesh: 'fsaverage5' })
      .then(setSurfaces)
      .catch((e) => setError(String(e)))
      .finally(() => setSurfLoading(false));
  }, [surfaceView, surfaces, surfLoading]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Brain Explorer</h1>
          <p className="text-base-content/50 mt-1 text-sm">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="border-base-300 bg-base-200 flex items-center gap-3 border-b px-4 py-2">
        <h1 className="text-sm font-semibold">Brain Explorer</h1>
        <select
          className="select select-bordered select-xs w-72"
          value={path}
          onChange={(e) => setPath(e.target.value)}>
          {recordings.map((r) => (
            <option key={r.path} value={r.path}>
              {r.name}
            </option>
          ))}
        </select>
        {sensors && (
          <span className="text-base-content/45 text-[11px]">
            {sensors.n_with_position}/{sensors.n_channels} sensors with position
            · {sensors.coordinate_frame}, {sensors.unit}
          </span>
        )}
        {loading && (
          <span className="text-base-content/40 text-[11px]">loading…</span>
        )}
        <div className="border-base-300 ml-2 flex overflow-hidden rounded-md border">
          {(['sensors', 'particles'] as const).map((v) => (
            <button
              key={v}
              type="button"
              onClick={() => setView(v)}
              className={`px-2 py-0.5 text-[11px] capitalize ${
                view === v
                  ? 'bg-primary text-primary-content'
                  : 'text-base-content/60'
              }`}>
              {v}
            </button>
          ))}
        </div>
        {view === 'sensors' && (
          <div className="border-base-300 ml-auto flex overflow-hidden rounded-md border">
            {(['brain', 'cortex'] as const).map((v) => (
              <button
                key={v}
                type="button"
                onClick={() => setSurfaceView(v)}
                className={`px-2 py-0.5 text-[11px] capitalize ${
                  surfaceView === v
                    ? 'bg-primary text-primary-content'
                    : 'text-base-content/60'
                }`}>
                {v}
                {v === 'cortex' && surfLoading ? ' …' : ''}
              </button>
            ))}
          </div>
        )}
      </div>

      {error && (
        <div className="rounded-box border-error/40 bg-error/10 text-error m-3 border px-3 py-2 text-xs">
          {error}
        </div>
      )}

      <div className="relative min-h-0 flex-1">
        {view === 'particles' ? (
          <BrainCanvas className="absolute inset-0" />
        ) : sensors || surfaces ? (
          <>
            <SensorScene
              sensors={sensors?.channels ?? []}
              surfaces={surfaceView === 'cortex' ? surfaces : null}
              showBrain={surfaceView === 'brain'}
            />
            {sensors && <SensorLegend sensors={sensors} />}
            {sensors &&
              sensors.n_with_position === 0 &&
              surfaceView === 'brain' && (
                <div className="text-base-content/40 pointer-events-none absolute inset-0 flex items-center justify-center text-sm">
                  This recording has no digitized sensor positions.
                </div>
              )}
          </>
        ) : (
          <div className="text-base-content/40 flex h-full items-center justify-center text-sm">
            {recordings.length === 0
              ? 'Import a recording with digitized sensor positions first.'
              : 'Select a recording.'}
          </div>
        )}
      </div>
    </div>
  );
}

function SensorScene({
  sensors,
  surfaces,
  showBrain,
}: {
  sensors: SensorChannel[];
  surfaces: SurfaceData | null;
  showBrain: boolean;
}) {
  const { positions, colors } = useMemo(() => {
    const pos: number[] = [];
    const col: number[] = [];
    const c = new THREE.Color();
    for (const s of sensors) {
      if (!s.position) continue;
      // MNE head coords: +x left, +y front, +z up (approx). Scene: x→x, z→y(up), y→-z(depth)
      pos.push(s.position[0], s.position[2], -s.position[1]);
      c.set(s.bad ? '#e5484d' : kindColor(s.kind));
      col.push(c.r, c.g, c.b);
    }
    return { positions: new Float32Array(pos), colors: new Float32Array(col) };
  }, [sensors]);

  return (
    <Canvas camera={{ position: [0, 0.02, -0.27], fov: 42 }}>
      <color attach="background" args={['#141416']} />
      <ambientLight intensity={0.6} />
      <Suspense fallback={null}>
        {/* Faint head outline for orientation when cortex is off */}
        <mesh position={[0, 0.01, 0]} scale={[0.95, 1.0, 1.12]}>
          <sphereGeometry args={[0.115, 24, 16]} />
          <meshBasicMaterial
            color="#64748b"
            wireframe
            transparent
            opacity={0.07}
            depthWrite={false}
          />
        </mesh>
        <points>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[positions, 3]}
            />
            <bufferAttribute attach="attributes-color" args={[colors, 3]} />
          </bufferGeometry>
          <pointsMaterial size={0.013} vertexColors sizeAttenuation />
        </points>
        {showBrain && <BrainParticles />}
        {surfaces && <CortexLayer surfaces={surfaces} kind="infl" />}
        {/* Faint head-frame axes for orientation reference */}
        <axesHelper args={[0.15]} position={[0, 0.1, 0]} />
      </Suspense>
      <OrbitControls target={[0, 0.02, 0]} enableDamping />
    </Canvas>
  );
}

/** Inflated fsaverage hemispheres as translucent meshes, head-frame metres. */
function CortexLayer({
  surfaces,
  kind,
}: {
  surfaces: SurfaceData;
  kind: 'pial' | 'infl';
}) {
  const geos = useMemo(() => {
    const out: {
      key: string;
      geometry: THREE.BufferGeometry;
      left: boolean;
    }[] = [];
    for (const [key, mesh] of Object.entries(surfaces.surfaces)) {
      if (!key.startsWith(`${kind}_`)) continue;
      // Same head→scene mapping as sensors: (x, z, -y)
      const pos = new Float32Array(mesh.vertices.length * 3);
      mesh.vertices.forEach((v, i) => {
        pos[i * 3] = v[0];
        pos[i * 3 + 1] = v[2];
        pos[i * 3 + 2] = -v[1];
      });
      const idx = new Uint32Array(mesh.faces.length * 3);
      mesh.faces.forEach((f, i) => {
        idx[i * 3] = f[0];
        idx[i * 3 + 1] = f[1];
        idx[i * 3 + 2] = f[2];
      });
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeVertexNormals();
      out.push({ key, geometry: g, left: key.endsWith('left') });
    }
    return out;
  }, [surfaces, kind]);

  return (
    <>
      {geos.map((g) => (
        <group key={g.key}>
          <mesh geometry={g.geometry}>
            {/* neutral slate — sensor kind colours must stay distinguishable */}
            <meshStandardMaterial
              color={g.left ? '#6f87a8' : '#8298b5'}
              transparent
              opacity={0.45}
              side={THREE.DoubleSide}
              depthWrite={false}
            />
          </mesh>
          {/* wireframe overlay so the folded structure reads at a glance */}
          <mesh geometry={g.geometry}>
            <meshBasicMaterial
              color="#cfe3ff"
              wireframe
              transparent
              opacity={0.12}
              depthWrite={false}
            />
          </mesh>
        </group>
      ))}
    </>
  );
}
