import json
import matplotlib.pyplot as plt
import os

def plot_cube(ax, bin_data, container_size, colors, show_grids=True):
    if not bin_data:
        ax.axis('off')
        return
        
    L, W, H = container_size
    ax.margins(0)
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=30, azim=-60)
    
    if show_grids:
        for val in range(0, L+1, 20):
            ax.plot([val, val], [0, W], [0, 0], color='gray', alpha=0.4, linestyle='--', zorder=0)
            ax.plot([0, L], [val, val], [0, 0], color='gray', alpha=0.4, linestyle='--', zorder=0)
    

    items = bin_data.get('items', [])
    n = len(items)

    def get_depth(item):
        pos = item.get('position', [item.get('x',0), item.get('y',0), item.get('z',0)])
        cx = pos[0] + item['l'] / 2
        cy = pos[1] + item['w'] / 2
        cz = pos[2] + item['h'] / 2
        return 0.433 * cx - 0.75 * cy + 0.5 * cz

    if n > 0:
        adj = {i: set() for i in range(n)}
        in_degree = {i: 0 for i in range(n)}

        for i in range(n):
            for j in range(n):
                if i == j: continue
                A, B = items[i], items[j]
                Ax0, Ay0, Az0 = A.get('position', [A.get('x',0), A.get('y',0), A.get('z',0)])
                Ax1, Ay1, Az1 = Ax0 + A['l'], Ay0 + A['w'], Az0 + A['h']
                
                Bx0, By0, Bz0 = B.get('position', [B.get('x',0), B.get('y',0), B.get('z',0)])
                Bx1, By1, Bz1 = Bx0 + B['l'], By0 + B['w'], Bz0 + B['h']
                
                # A is strictly behind B if behind in at least one axis and not in front in any
                beh_x = Ax1 <= Bx0; beh_y = Ay0 >= By1; beh_z = Az1 <= Bz0
                front_x = Ax0 >= Bx1; front_y = Ay1 <= By0; front_z = Az0 >= Bz1
                
                if (beh_x or beh_y or beh_z) and not (front_x or front_y or front_z):
                    adj[i].add(j)

        for i in range(n):
            for j in adj[i]:
                in_degree[j] += 1

        import heapq
        queue = []
        for i in range(n):
            if in_degree[i] == 0:
                heapq.heappush(queue, (get_depth(items[i]), i))
                
        sorted_items = []
        while len(sorted_items) < n:
            if queue:
                _, u = heapq.heappop(queue)
                sorted_items.append(items[u])
                for v in adj[u]:
                    in_degree[v] -= 1
                    if in_degree[v] == 0:
                        heapq.heappush(queue, (get_depth(items[v]), v))
            else:
                # Cycle detected! Break it by forcefully queuing the remaining
                # node with the smallest center_depth (furthest away)
                rem = [i for i in range(n) if in_degree[i] > 0]
                if not rem: break
                best_u = min(rem, key=lambda i: get_depth(items[i]))
                in_degree[best_u] = 0
                heapq.heappush(queue, (get_depth(items[best_u]), best_u))
                
        items = sorted_items
    # Disable Matplotlib's automatic 3D depth re-sorting of artists.
    # Without this, Matplotlib overrides our sort order when drawing.
    ax.computed_zorder = False

    for i, item in enumerate(items):
        pos = item.get('position', [item.get('x',0), item.get('y',0), item.get('z',0)])
        x, y, z = pos[0], pos[1], pos[2]
        l, w, h = item['l'], item['w'], item['h']
        color = colors[item.get('family_id', 0) % len(colors)]
        col = ax.bar3d(x, y, z, l, w, h, color=color, alpha=0.8,
                       edgecolor='black', linewidth=0.5, shade=True)
        col.set_zorder(i + 1)  # farthest=1, nearest=N → nearest drawn on top

    # Wireframe: each of the 12 container edges gets its own depth-based zorder
    # so back edges appear behind boxes and front edges appear in front
    n = len(items)
    if n > 0:
        depths = sorted([get_depth(it) for it in items])
        min_d, max_d = depths[0], depths[-1]
        d_range = max(max_d - min_d, 1.0)
    else:
        min_d, d_range = 0, 1.0

    def wire_zo(mx, my, mz):
        d = 0.433 * mx - 0.75 * my + 0.5 * mz
        frac = (d - min_d) / d_range
        return max(0, min(n, int(round(frac * n))))

    wire_edges = [
        # Bottom 4
        ([0,L],[0,0],[0,0],    L/2, 0,   0  ),
        ([0,0],[0,W],[0,0],    0,   W/2, 0  ),
        ([L,L],[0,W],[0,0],    L,   W/2, 0  ),
        ([0,L],[W,W],[0,0],    L/2, W,   0  ),
        # Top 4
        ([0,L],[0,0],[H,H],    L/2, 0,   H  ),
        ([0,0],[0,W],[H,H],    0,   W/2, H  ),
        ([L,L],[0,W],[H,H],    L,   W/2, H  ),
        ([0,L],[W,W],[H,H],    L/2, W,   H  ),
        # Vertical 4
        ([0,0],[0,0],[0,H],    0,   0,   H/2),
        ([L,L],[0,0],[0,H],    L,   0,   H/2),
        ([L,L],[W,W],[0,H],    L,   W,   H/2),
        ([0,0],[W,W],[0,H],    0,   W,   H/2),
    ]
    for xs, ys, zs, mx, my, mz in wire_edges:
        ax.plot(xs, ys, zs, color='black', alpha=0.6, zorder=wire_zo(mx, my, mz))

    ax.set_xlim(0, L); ax.set_ylim(0, W); ax.set_zlim(0, H)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])

    fur = bin_data.get('fur')
    if fur is None:
        if items:
            from collections import Counter
            fam_counts = Counter(item.get('family_id', 0) for item in items)
            fur = max(fam_counts.values()) / len(items)
        else:
            fur = 0.0
    ax.text2D(0.5, 0.95, f"FUR: {fur*100:.1f}%", transform=ax.transAxes,
              ha='center', fontsize=16, fontweight='bold', color='dimgray')

def main():
    files = [('Model 1', 'sample_m1.json'), ('Model 2', 'sample_m2.json'), 
             ('Model 3', 'sample_m3.json'), ('Model 3 + Beam', 'sample_m3beam.json')]
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple', 'tab:brown']
    
    data_dict = {name: json.load(open(path))['bins'] for name, path in files if os.path.exists(path)}
    max_bins = max([len(b) for b in data_dict.values()], default=0)
    
    fig = plt.figure(figsize=(20, 5 * max_bins))
    for col, (name, _) in enumerate(files):
        for row in range(max_bins):
            ax = fig.add_subplot(max_bins, len(files), row * len(files) + col + 1, projection='3d')
            
            if row == 0:
                ax.set_title(name, fontsize=24, fontweight='bold', pad=15)
            if col == 0:
                ax.text2D(-0.1, 0.5, f"Container {row+1}", transform=ax.transAxes, 
                          rotation='vertical', va='center', ha='center', fontsize=20, fontweight='bold')
                          
            if row < len(data_dict.get(name, [])):
                plot_cube(ax, data_dict[name][row], [100, 100, 100], colors)
            else:
                ax.axis('off')
    plt.tight_layout()
    plt.savefig('visualize_grid.png', dpi=300)

if __name__ == "__main__":
    main()