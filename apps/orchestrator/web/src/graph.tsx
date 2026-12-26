export interface GraphData {
  nodes: Array<{ id: string; type: string; label: string; agent?: string; tool?: string }>;
  edges: Array<{ from: string; to: string; when?: string }>;
}

const WIDTH = 150;
const HEIGHT = 46;
const GAP_X = 22;
const GAP_Y = 38;
const NAMES: Record<string, string> = { agent: 'agent', tool: 'tool', decision: 'decision', map: 'for each', workflow: 'workflow', set: 'values', relay: 'plan and build', team: 'team' };

/** Puts every step below the steps that lead to it. Edges that go back up are loops. */
export function layers({ nodes, edges }: GraphData): Map<string, number> {
  const depth = new Map<string, number>([['start', 0]]);
  const out = new Map<string, string[]>();
  for (const { from, to } of edges) out.set(from, [...(out.get(from) ?? []), to]);
  const visit = (id: string, at: number, trail: Set<string>) => {
    for (const next of out.get(id) ?? []) {
      if (trail.has(next) || next === 'end') continue;
      if ((depth.get(next) ?? 0) >= at + 1) continue;
      depth.set(next, at + 1);
      visit(next, at + 1, new Set([...trail, next]));
    }
  };
  visit('start', 0, new Set(['start']));
  for (const { id } of nodes) if (!depth.has(id)) depth.set(id, 1);
  return depth;
}

/** Draws a workflow from top to bottom, which fits a phone. */
export function Graph({ graph, states }: { graph: GraphData; states: Record<string, string> }) {
  if (graph.nodes.length < 2) return null;
  const depth = layers(graph);
  const rows: string[][] = [];
  for (const { id } of graph.nodes) (rows[depth.get(id)! - 1] ??= []).push(id);
  const wide = Math.max(...rows.map((row) => row?.length ?? 0));
  const width = wide * (WIDTH + GAP_X) + 60;
  const height = rows.length * (HEIGHT + GAP_Y) - GAP_Y + 8;
  const place = new Map<string, { x: number; y: number }>();
  rows.forEach((row, y) => row?.forEach((id, x) => place.set(id, { x: (width - row.length * (WIDTH + GAP_X) + GAP_X) / 2 + x * (WIDTH + GAP_X), y: 4 + y * (HEIGHT + GAP_Y) })));
  const byId = new Map(graph.nodes.map((node) => [node.id, node]));
  return (
    <div class={wide > 3 ? 'graph wide' : 'graph'} role="img" aria-label={`Steps: ${graph.nodes.map((node) => node.label).join(', ')}`}>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`}>
        <defs>
          <marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M1 1 7 4 1 7" fill="none" stroke="context-stroke" stroke-width="1.4" />
          </marker>
        </defs>
        {graph.edges.map(({ from, to }) => {
          const a = place.get(from);
          const b = place.get(to);
          if (!a || !b) return null;
          if (b.y > a.y) {
            const [x1, y1, x2, y2] = [a.x + WIDTH / 2, a.y + HEIGHT, b.x + WIDTH / 2, b.y - 2];
            const mid = (y1 + y2) / 2;
            return <path class="edge" marker-end="url(#tip)" d={`M${x1} ${y1}C${x1} ${mid} ${x2} ${mid} ${x2} ${y2}`} />;
          }
          const side = Math.max(a.x, b.x) + WIDTH;
          return <path class="edge back" marker-end="url(#tip)" d={`M${a.x + WIDTH} ${a.y + HEIGHT / 2}C${side + 34} ${a.y + HEIGHT / 2} ${side + 34} ${b.y + HEIGHT / 2} ${b.x + WIDTH + 2} ${b.y + HEIGHT / 2}`} />;
        })}
        {[...place].map(([id, { x, y }]) => {
          const node = byId.get(id)!;
          const about = node.agent ?? node.tool ?? NAMES[node.type] ?? node.type;
          return (
            <g class={states[id] ?? ''} transform={`translate(${x} ${y})`}>
              <rect width={WIDTH} height={HEIGHT} rx="9" />
              <text x="12" y="20">{short(node.label, 18)}</text>
              <text class="kind" x="12" y="36">{short(about === node.label ? (NAMES[node.type] ?? node.type) : about, 22)}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

const short = (text: string, max: number) => (text.length > max ? `${text.slice(0, max - 1)}…` : text);
