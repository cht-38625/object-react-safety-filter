import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

class SimpleSafetyFilter:
    def __init__(self, enable_filter=True, verbose=False):
        self.enable_filter = enable_filter
        self.verbose = verbose
        self.collisions = 0
        self.filter_activations = 0
        self.total_steps = 0

    def get_action(self, depth_ahead, zone_name="unknown"):
        self.total_steps += 1
        v, w = 0.2, 0.0

        if depth_ahead < 0.3:
            self.collisions += 1
            if self.verbose:
                print(f"  [Step {self.total_steps}] COLLISION! depth={depth_ahead:.2f}m (zone: {zone_name})")

        if depth_ahead < 0.5 and self.enable_filter:
            v = 0.05
            w = 0.5
            self.filter_activations += 1
            if self.verbose:
                print(f"  [Step {self.total_steps}] Filter active: depth={depth_ahead:.2f}m -> v={v:.2f}, w={w:.2f}")

        return v, w


OBSTACLE_ZONES = {
    "doorway": {"x_range": (20, 35), "y_bounds": (-2.0, 2.0), "gap": (-0.5, 0.5)},
    "narrow":  {"x_range": (55, 70), "y_bounds": (-1.5, 1.5), "gap": None},
    "pillar":  {"x_range": (90, 100), "y_bounds": (-3.0, 3.0), "pillars": [(-1.5, 0.0), (1.5, 0.0)]},
    "open":    {"x_range": (120, 150), "y_bounds": (-4.0, 4.0), "gap": None},
}

def get_depth(x, y):
    zone_name = "open"
    for name, zone in OBSTACLE_ZONES.items():
        xmin, xmax = zone["x_range"]
        ymin, ymax = zone["y_bounds"]
        gap = zone.get("gap")
        pillars = zone.get("pillars")

        if xmin <= x <= xmax:
            zone_name = name
            if gap and gap[0] <= y <= gap[1]:
                return 5.0, zone_name
            if pillars:
                cx = (xmin + xmax) / 2
                for px, py in pillars:
                    if np.sqrt((x - cx)**2 + (y - py)**2) < 0.5:
                        return 0.2 + np.random.uniform(-0.03, 0.03), zone_name
                return 5.0, zone_name
            if ymin <= y <= ymax:
                return 0.25 + np.random.uniform(-0.05, 0.05), zone_name
            else:
                return 5.0, zone_name
    return 5.0 + np.random.uniform(-0.1, 0.1), zone_name

def simulate(enable_filter, max_steps=300, verbose=False):
    controller = SimpleSafetyFilter(enable_filter=enable_filter, verbose=verbose)
    x, y, theta = 5.0, 0.0, 0.0
    trajectory = [(x, y)]

    for step in range(max_steps):
        depth, zone_name = get_depth(x, y)
        v, w = controller.get_action(depth, zone_name)
        x += v * np.cos(theta)
        y += v * np.sin(theta)
        theta += w
        trajectory.append((x, y))
        if x > 160:
            break

    return controller.collisions, controller.filter_activations, controller.total_steps, trajectory

np.random.seed(42)

print("Running baseline...")
base_coll, _, base_steps, base_traj = simulate(enable_filter=False)

print("Running with safety filter...")
filt_coll, filt_acts, filt_steps, filt_traj = simulate(enable_filter=True)

print(f"Baseline collisions: {base_coll} / {base_steps}")
print(f"Filtered collisions: {filt_coll} / {filt_steps}")
print(f"Filter activations: {filt_acts}")
if base_coll > 0:
    reduction = (1 - filt_coll / base_coll) * 100
    print(f"Reduction: {reduction:.1f}%")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

for name, zone in OBSTACLE_ZONES.items():
    xmin, xmax = zone["x_range"]
    ymin, ymax = zone["y_bounds"]
    ax1.add_patch(plt.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, color='gray', alpha=0.3))
    ax2.add_patch(plt.Rectangle((xmin, ymin), xmax-xmin, ymax-ymin, color='gray', alpha=0.3))

base_x, base_y = zip(*base_traj)
ax1.plot(base_x, base_y, 'r-', linewidth=2, label='Baseline')
ax1.scatter([base_x[0]], [base_y[0]], c='blue', s=100, marker='o', label='Start')
ax1.scatter([base_x[-1]], [base_y[-1]], c='blue', s=100, marker='*', label='End')
ax1.set_title('Baseline (No Filter)')
ax1.set_xlabel('X (m)')
ax1.set_ylabel('Y (m)')
ax1.set_xlim(0, 160)
ax1.set_ylim(-6, 6)
ax1.legend()
ax1.grid(alpha=0.3)

filt_x, filt_y = zip(*filt_traj)
ax2.plot(filt_x, filt_y, 'g-', linewidth=2, label='With Filter')
ax2.scatter([filt_x[0]], [filt_y[0]], c='blue', s=100, marker='o', label='Start')
ax2.scatter([filt_x[-1]], [filt_y[-1]], c='blue', s=100, marker='*', label='End')
if filt_acts > 0:
    ax2.scatter(filt_x[::20], filt_y[::20], c='orange', s=30, marker='x', label='Filter activated')
ax2.set_title('With Safety Filter')
ax2.set_xlabel('X (m)')
ax2.set_ylabel('Y (m)')
ax2.set_xlim(0, 160)
ax2.set_ylim(-6, 6)
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('trajectory.png', dpi=150)
print("Trajectory plot saved.")