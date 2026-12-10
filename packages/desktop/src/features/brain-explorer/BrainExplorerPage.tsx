import { Suspense, useEffect, useMemo, useState } from 'react';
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

export function BrainExplorerPage() {
  const project = useProjectStore((s) => s.current);
  const recordings = useDatasetStore((s) => s.recordings);
  const refreshRecordings = useDatasetStore((s) => s.refresh);
  const [path, setPath] = useState('');
  const [sensors, setSensors] = useState<SensorData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [showCortex, setShowCortex] = useState(false);
  const [surfaces, setSurfaces] = useState<SurfaceData | null>(null);
  const [surfLoading, setSurfLoading] = useState(false);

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

  // fsaverage atlas is recording-independent — fetch once on first toggle.
  useEffect(() => {
    if (!showCortex || surfaces || surfLoading) return;
    setSurfLoading(true);
    engineCall<SurfaceData>('brain.surfaces', { mesh: 'fsaverage5' })
      .then(setSurfaces)
      .catch((e) => setError(String(e)))
      .finally(() => setSurfLoading(false));
  }, [showCortex, surfaces, surfLoading]);

  if (!project) {
    return (
      <div className="flex h-full items-center justify-center p-8 text-center">
        <div>
          <h1 className="text-base font-semibold">Brain Explorer</h1>
          <p className="mt-1 text-sm text-base-content/50">
            Open or create a project from the Overview page first.
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex items-center gap-3 border-b border-base-300 bg-base-200 px-4 py-2">
        <h1 className="text-sm font-semibold">Brain Explorer</h1>
        <select
          className="select select-bordered select-xs w-72"
          value={path}
          onChange={(e) => setPath(e.target.value)}
        >
          {recordings.map((r) => (
            <option key={r.path} value={r.path}>
              {r.name}
            </option>
          ))}
        </select>
        {sensors && (
          <span className="text-[11px] text-base-content/45">
            {sensors.n_with_position}/{sensors.n_channels} sensors with position
            · {sensors.coordinate_frame}, {sensors.unit}
          </span>
        )}
        {loading && (
          <span className="text-[11px] text-base-content/40">loading…</span>
        )}
        <label className="ml-auto flex cursor-pointer items-center gap-1.5 text-[11px] text-base-content/60">
          <input
            type="checkbox"
            className="checkbox checkbox-xs"
            checked={showCortex}
            onChange={(e) => setShowCortex(e.target.checked)}
          />
          Cortex {surfLoading && '(loading atlas…)'}
        </label>
      </div>

      {error && (
        <div className="m-3 rounded-box border border-error/40 bg-error/10 px-3 py-2 text-xs text-error">
          {error}
        </div>
      )}

      <div className="relative min-h-0 flex-1">
        {sensors || surfaces ? (
          <>
            <SensorScene
              sensors={sensors?.channels ?? []}
              surfaces={showCortex ? surfaces : null}
            />
            {sensors &&
              sensors.n_with_position === 0 &&
              showCortex === false && (
                <div className="pointer-events-none absolute inset-0 flex items-center justify-center text-sm text-base-content/40">
                  This recording has no digitized sensor positions.
                </div>
              )}
          </>
        ) : (
          <div className="flex h-full items-center justify-center text-sm text-base-content/40">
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
  surfaces
}: {
  sensors: SensorChannel[];
  surfaces: SurfaceData | null;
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
    <Canvas camera={{ position: [0.25, 0.15, 0.35], fov: 50 }}>
      <color attach="background" args={['#141416']} />
      <ambientLight intensity={0.6} />
      <Suspense fallback={null}>
        <points>
          <bufferGeometry>
            <bufferAttribute
              attach="attributes-position"
              args={[positions, 3]}
            />
            <bufferAttribute attach="attributes-color" args={[colors, 3]} />
          </bufferGeometry>
          <pointsMaterial size={0.008} vertexColors sizeAttenuation />
        </points>
        {surfaces && <CortexLayer surfaces={surfaces} kind="infl" />}
        {/* Faint head-frame axes for orientation reference */}
        <axesHelper args={[0.15]} position={[0, 0.1, 0]} />
      </Suspense>
      <OrbitControls enableDamping />
    </Canvas>
  );
}

/** Inflated fsaverage hemispheres as translucent meshes, head-frame metres. */
function CortexLayer({
  surfaces,
  kind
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
        <mesh key={g.key} geometry={g.geometry}>
          <meshStandardMaterial
            color={g.left ? '#8ab4f8' : '#6ee7b7'}
            transparent
            opacity={0.3}
            side={THREE.DoubleSide}
            depthWrite={false}
          />
        </mesh>
      ))}
    </>
  );
}
