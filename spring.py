import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, TextBox

fig, (ax, ax_force) = plt.subplots(1, 2, figsize=(14, 8))
plt.subplots_adjust(bottom=0.45, wspace=0.3, right=0.85)

# Initial values
init_len2 = 10.0
init_len1, init_ang1 = 1.0 * init_len2, 180.0
init_ang2 = 90.0
init_px, init_py = -10.0, 30.0
init_k, init_rest_len = 1.0, 10.0
init_fdir = -20.0
init_circle_diam = 5.0

# Create slider axes
slider_specs = [
    (0.25, 0.33, 0.50, 0.02),
    (0.25, 0.28, 0.50, 0.02),
    (0.25, 0.23, 0.50, 0.02),
    (0.25, 0.18, 0.50, 0.02),
    (0.25, 0.13, 0.50, 0.02),
    (0.25, 0.08, 0.50, 0.02),
    (0.25, 0.03, 0.50, 0.02),
]

s_len1 = Slider(plt.axes(slider_specs[0]), 'Spring Lever Length (mm)', 5.0, 100.0, valinit=init_len1)
s_ang1 = Slider(plt.axes(slider_specs[1]), 'Spring Lever Angle', 0.0, 360.0, valinit=init_ang1)
s_ang2 = Slider(plt.axes(slider_specs[2]), 'Bearing Lever Angle', 0.0, 360.0, valinit=init_ang2)
s_fdir = Slider(plt.axes(slider_specs[3]), 'Force Direction', -90.0, 0.0, valinit=init_fdir)
s_rot = Slider(plt.axes(slider_specs[4]), 'Body Rotation', 0.0, 30.0, valinit=0.0)
s_px = Slider(plt.axes(slider_specs[5]), 'Point X', -100.0, 100.0, valinit=init_px)
s_py = Slider(plt.axes(slider_specs[6]), 'Point Y', -100.0, 100.0, valinit=init_py)

# Text input boxes
tb_k_ax = plt.axes([0.88, 0.38, 0.08, 0.04])
tb_k = TextBox(tb_k_ax, 'Spring k (N/mm)  ', initial=str(init_k))
tb_rest_ax = plt.axes([0.88, 0.30, 0.08, 0.04])
tb_rest = TextBox(tb_rest_ax, 'Rest Len (mm)  ', initial=str(init_rest_len))
tb_len2_ax = plt.axes([0.88, 0.22, 0.08, 0.04])
tb_len2 = TextBox(tb_len2_ax, 'Bearing Len (mm)  ', initial=str(init_len2))
tb_diam_ax = plt.axes([0.88, 0.14, 0.08, 0.04])
tb_diam = TextBox(tb_diam_ax, 'Bearing Diam (mm)  ', initial=str(init_circle_diam))

params = {'k': init_k, 'rest_len': init_rest_len, 'len2': init_len2, 'circle_diam': init_circle_diam}

def lever_end(length, angle_deg):
    rad = np.radians(angle_deg)
    return length * np.cos(rad), length * np.sin(rad)

def calc_force(len1, ang1, len2, ang2, rot, px, py, k, rest_len, fdir):
    """rot can be a scalar or array."""
    rad1 = np.radians(ang1 + rot)
    x1, y1 = len1 * np.cos(rad1), len1 * np.sin(rad1)
    rad2 = np.radians(ang2 + rot)
    x2, y2 = len2 * np.cos(rad2), len2 * np.sin(rad2)
    # Spring force: F = k * (dist - rest_len) along spring direction
    dx, dy = px - x1, py - y1
    dist = np.sqrt(dx**2 + dy**2)
    with np.errstate(divide='ignore', invalid='ignore'):
        fx = k * (1 - rest_len / dist) * dx
        fy = k * (1 - rest_len / dist) * dy
    # Moment about origin: r x F = x1*fy - y1*fx
    moment = x1 * fy - y1 * fx
    # Moment arm for force at lever 2 tip in direction fdir
    fdir_rad = np.radians(fdir)
    moment_arm = x2 * np.sin(fdir_rad) - y2 * np.cos(fdir_rad)
    with np.errstate(divide='ignore', invalid='ignore'):
        force = np.where(np.abs(moment_arm) < 1e-6, np.inf, moment / moment_arm)
    return force

x1, y1 = lever_end(init_len1, init_ang1)
x2, y2 = lever_end(init_len2, init_ang2)

line1, = ax.plot([0, x1], [0, y1], 'b-o', linewidth=2, markersize=6, label='Spring Lever')
line2, = ax.plot([0, x2], [0, y2], 'r-o', linewidth=2, markersize=6, label='Bearing Lever')
# Spring segments: gray for rest length, green for stretch
conn_dist = np.hypot(x1 - init_px, y1 - init_py)
rest_frac = min(init_rest_len / conn_dist, 1.0) if conn_dist > 0 else 1.0
split_x = init_px + rest_frac * (x1 - init_px)
split_y = init_py + rest_frac * (y1 - init_py)
line_rest, = ax.plot([init_px, split_x], [init_py, split_y], '-o', color='gray', linewidth=1.5, markersize=6, label='Rest Length')
line_conn, = ax.plot([split_x, x1], [split_y, y1], 'g--o', linewidth=1.5, markersize=6, label='Stretch')
pivot, = ax.plot(0, 0, 'ko', markersize=8, zorder=5)

# Force direction arrow
fdir_rad0 = np.radians(init_fdir)
force_arrow = ax.annotate('', xy=(x2 + np.cos(fdir_rad0), y2 + np.sin(fdir_rad0)),
    xytext=(x2, y2), arrowprops=dict(arrowstyle='->', color='purple', lw=2))

# Bearing circle
radius0 = init_circle_diam / 2
bearing_circle = plt.Circle((x2, y2), radius0, fill=False, color='red', linewidth=1.5)
ax.add_patch(bearing_circle)

# Tangent line (perpendicular to force direction, at circle surface)
# Tangent is perpendicular to force dir: direction rotated 90 degrees
tang_perp_x, tang_perp_y = -np.sin(fdir_rad0), np.cos(fdir_rad0)
# Contact point on circle in force direction
contact_x = x2 + radius0 * np.cos(fdir_rad0)
contact_y = y2 + radius0 * np.sin(fdir_rad0)
tang_half = radius0 * 0.8
tangent_line, = ax.plot(
    [contact_x - tang_half * tang_perp_x, contact_x + tang_half * tang_perp_x],
    [contact_y - tang_half * tang_perp_y, contact_y + tang_half * tang_perp_y],
    'm-', linewidth=2)

view_lim = 5 * init_len2
ax.set_xlim(-view_lim, view_lim)
ax.set_ylim(-view_lim, view_lim)
ax.set_aspect('equal')
ax.axhline(y=0, color='k', linewidth=0.5)
ax.axvline(x=0, color='k', linewidth=0.5)
ax.grid(True, alpha=0.3)
ax.legend(loc='lower right')
ax.set_title('Lever Mechanism')

conn_len = np.hypot(init_px - x1, init_py - y1)
init_force = calc_force(init_len1, init_ang1, init_len2, init_ang2, 0, init_px, init_py, init_k, init_rest_len, init_fdir)
info_text = ax.text(0.02, 0.98,
    f'Spring Length: {conn_len:.2f} mm\n'
    f'Required Force: {init_force:.2f} N',
    transform=ax.transAxes, verticalalignment='top', fontsize=10, family='monospace')

# Force vs rotation plot
rot_range = np.linspace(0, 30, 200)
init_forces = calc_force(init_len1, init_ang1, init_len2, init_ang2, rot_range, init_px, init_py, init_k, init_rest_len, init_fdir)
force_line, = ax_force.plot(rot_range, init_forces, 'purple', linewidth=2)
rot_marker, = ax_force.plot(0, init_force, 'ko', markersize=8)
ax_force.set_xlabel('Body Rotation (deg)')
ax_force.set_ylabel('Required Bearing Lever Force (N)')
ax_force.set_title('Force vs Rotation')
ax_force.grid(True, alpha=0.3)
ax_force.axhline(y=0, color='k', linewidth=0.5)
ax_force.set_ylim(0, 100)
# Horizontal reference lines every 100N (updated dynamically)
force_hlines = []

def update(val):
    rot = s_rot.val
    len1, ang1, ang2 = s_len1.val, s_ang1.val, s_ang2.val
    fdir = s_fdir.val
    px, py = s_px.val, s_py.val
    len2 = params['len2']
    k, rest_len = params['k'], params['rest_len']
    radius = params['circle_diam'] / 2

    x1, y1 = lever_end(len1, ang1 + rot)
    x2, y2 = lever_end(len2, ang2 + rot)

    line1.set_data([0, x1], [0, y1])
    line2.set_data([0, x2], [0, y2])

    # Split spring into rest (gray) and stretch (green)
    conn_dist = np.hypot(x1 - px, y1 - py)
    rest_frac = min(rest_len / conn_dist, 1.0) if conn_dist > 0 else 1.0
    split_x = px + rest_frac * (x1 - px)
    split_y = py + rest_frac * (y1 - py)
    line_rest.set_data([px, split_x], [py, split_y])
    line_conn.set_data([split_x, x1], [split_y, y1])

    # Force arrow
    fdir_rad = np.radians(fdir)
    fdx, fdy = np.cos(fdir_rad), np.sin(fdir_rad)
    force_arrow.set_position((x2, y2))
    force_arrow.xy = (x2 + fdx, y2 + fdy)

    # Bearing circle
    bearing_circle.set_center((x2, y2))
    bearing_circle.set_radius(radius)

    # Tangent line at contact point
    contact_x = x2 + radius * fdx
    contact_y = y2 + radius * fdy
    tang_px, tang_py = -fdy, fdx  # perpendicular to force direction
    tang_half = radius * 1.6
    tangent_line.set_data(
        [contact_x - tang_half * tang_px, contact_x + tang_half * tang_px],
        [contact_y - tang_half * tang_py, contact_y + tang_half * tang_py])

    spring_len = np.hypot(px - x1, py - y1)
    force = calc_force(len1, ang1, len2, ang2, rot, px, py, k, rest_len, fdir)

    info_text.set_text(
        f'Spring Length: {spring_len:.2f} mm\n'
        f'Required Force: {force:.2f} N')

    # Update force vs rotation curve
    forces = calc_force(len1, ang1, len2, ang2, rot_range, px, py, k, rest_len, fdir)
    view_lim = 5 * len2
    ax.set_xlim(-view_lim, view_lim)
    ax.set_ylim(-view_lim, view_lim)
    force_line.set_ydata(forces)
    rot_marker.set_data([rot], [force])
    finite = forces[np.isfinite(forces)]
    if len(finite) > 0:
        max_val = max(finite.max(), 1)
        y_top = int(np.ceil(max_val / 100)) * 100
        ax_force.set_ylim(0, y_top)
        # Update horizontal lines every 100N
        for hl in force_hlines:
            hl.remove()
        force_hlines.clear()
        for y in range(100, y_top + 1, 100):
            force_hlines.append(ax_force.axhline(y=y, color='silver', linewidth=0.8, linestyle='--', zorder=0))
    fig.canvas.draw_idle()

for s in [s_len1, s_ang1, s_ang2, s_fdir, s_rot, s_px, s_py]:
    s.on_changed(update)

def on_k_change(text):
    try:
        params['k'] = float(text)
        update(None)
    except ValueError:
        pass

def on_rest_change(text):
    try:
        params['rest_len'] = float(text)
        update(None)
    except ValueError:
        pass

def on_len2_change(text):
    try:
        params['len2'] = float(text)
        update(None)
    except ValueError:
        pass

def on_diam_change(text):
    try:
        params['circle_diam'] = float(text)
        update(None)
    except ValueError:
        pass

tb_k.on_submit(on_k_change)
tb_rest.on_submit(on_rest_change)
tb_len2.on_submit(on_len2_change)
tb_diam.on_submit(on_diam_change)

plt.show()
