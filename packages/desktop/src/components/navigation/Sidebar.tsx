import {
  Boxes,
  Brain,
  FileText,
  FlaskConical,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  ScanSearch,
  Workflow
} from 'lucide-react';
import type { WorkspaceId } from '../../types';

export interface NavItem {
  id: WorkspaceId;
  label: string;
  icon: typeof LayoutDashboard;
  path: string;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard, path: '/' },
  { id: 'data', label: 'Data Explorer', icon: ScanSearch, path: '/data' },
  { id: 'brain', label: 'Brain Explorer', icon: Brain, path: '/brain' },
  { id: 'models', label: 'Model Laboratory', icon: Boxes, path: '/models' },
  {
    id: 'experiments',
    label: 'Experiment Studio',
    icon: Workflow,
    path: '/experiments'
  },
  {
    id: 'analytics',
    label: 'Visual Analytics',
    icon: FlaskConical,
    path: '/analytics'
  },
  { id: 'reports', label: 'Research Reports', icon: FileText, path: '/reports' }
];

interface SidebarProps {
  collapsed: boolean;
  current: WorkspaceId;
  onNavigate: (id: WorkspaceId) => void;
  onToggle: () => void;
}

export function Sidebar({
  collapsed,
  current,
  onNavigate,
  onToggle
}: SidebarProps) {
  return (
    <aside
      className={`flex h-full flex-col border-r border-base-300 bg-base-200 transition-[width] duration-150 ${
        collapsed ? 'w-12' : 'w-52'
      }`}
    >
      <div className="flex h-10 items-center justify-between border-b border-base-300 px-2">
        {!collapsed && (
          <span className="truncate px-1 text-xs font-semibold tracking-wide text-base-content/70">
            UNIVERSAL BRAIN
          </span>
        )}
        <button
          className="btn btn-ghost btn-xs btn-square"
          onClick={onToggle}
          title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? (
            <PanelLeftOpen size={14} />
          ) : (
            <PanelLeftClose size={14} />
          )}
        </button>
      </div>
      <nav className="flex-1 overflow-y-auto py-1">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = current === item.id;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              title={collapsed ? item.label : undefined}
              className={`flex w-full items-center gap-2 px-3 py-1.5 text-left text-[13px] transition-colors ${
                active
                  ? 'bg-primary/15 text-primary'
                  : 'text-base-content/70 hover:bg-base-300/60 hover:text-base-content'
              } ${collapsed ? 'justify-center' : ''}`}
            >
              <Icon size={15} className="shrink-0" />
              {!collapsed && <span className="truncate">{item.label}</span>}
            </button>
          );
        })}
      </nav>
    </aside>
  );
}
