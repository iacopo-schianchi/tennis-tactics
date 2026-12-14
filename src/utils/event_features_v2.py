import numpy as np
import pandas as pd

FEATURE_COLS_V2 = [
    "x_scaled", "y_scaled", "is_missing", "vx", "vy", "ax", "ay",
    "speed", "accel", "angle", "delta_angle",
]

MAX_GAP = 15
N_FIT = 5

def calculate_motion_metrics(df, fps=30):
    df = df.reset_index(drop=True).copy()
    n = len(df)

    x_coords = df['x_px']
    y_coords = df['y_px']

    is_missing = df['is_missing'].to_numpy(dtype=bool) | ~np.isfinite(x_coords) | ~np.isfinite(y_coords)

    valid = ~is_missing

    new_rows = []

    def wrap_angle(a):
        return ((a + np.pi) % (2 * np.pi)) - np.pi

    for i in range(n):
        x, y = x_coords[i], y_coords[i]

        if i <= 2 or not valid[i]:
            vx, vy = 0.0, 0.0

        elif i == n - 1:
            if valid[i - 1]:
                vx = (x - x_coords[i - 1]) * fps
                vy = (y - y_coords[i - 1]) * fps
            else:
                vx, vy = 0.0, 0.0

        else:
            if valid[i - 1] and valid[i + 1]:
                vx = (x_coords[i + 1] - x_coords[i - 1]) * fps / 2
                vy = (y_coords[i + 1] - y_coords[i - 1]) * fps / 2
            else:
                vx, vy = 0.0, 0.0

        speed = np.hypot(vx, vy)

        if i <= 2:
            angle = 0.0
        elif speed < 0.1:
            angle = new_rows[i - 1]['angle']
        else:
            angle = np.arctan2(vy, vx)

        if i <= 2:
            delta_angle = 0.0
        else:
            raw_delta = angle - new_rows[i - 1]['angle']
            delta_angle = wrap_angle(raw_delta) * fps

        row = {
            'visibility': int(valid[i]),
            'x_px': x,
            'y_px': y,
            'is_missing': int(is_missing[i]),
            'vx': vx,
            'vy': vy,
            'ax': 0.0,
            'ay': 0.0,
            'angle': angle,
            'delta_angle': delta_angle,
            'speed': speed,
            'accel': 0.0
        }

        new_rows.append(row)

        if i >= 4:
            ax = (vx - new_rows[i - 2]['vx']) * fps / 2
            ay = (vy - new_rows[i - 2]['vy']) * fps / 2

            new_rows[i - 1]['ax'] = ax
            new_rows[i - 1]['ay'] = ay
            new_rows[i - 1]['accel'] = np.hypot(ax, ay)

    if n >= 2:
        ax = (new_rows[-1]['vx'] - new_rows[-2]['vx']) * fps
        ay = (new_rows[-1]['vy'] - new_rows[-2]['vy']) * fps

        new_rows[-1]['ax'] = ax
        new_rows[-1]['ay'] = ay
        new_rows[-1]['accel'] = np.hypot(ax, ay)

    motion_df = pd.DataFrame(new_rows)

    if 'status' in df.columns:
        motion_df['status'] = df['status'].values

    return motion_df

def get_scale(coords):
    tl, tr, bl, br = np.asarray(coords)
    far_width = np.linalg.norm(tr - tl)
    near_width = np.linalg.norm(br - bl)
    return (far_width + near_width) / 2


def extrapolate(t_known, values, t_new, degree):
    degree = min(degree, len(t_known) - 2) # more than min to reduce noise impact
    curve = np.polyfit(t_known, values, degree)
    return np.polyval(curve, t_new)


def fill_gaps_two_sided(df_in):
    df = df_in.copy()

    x = df['x_px'].copy()
    y = df['y_px'].copy()
    missing = df['is_missing'].to_numpy(dtype=bool).copy()

    x[missing] = np.nan
    y[missing] = np.nan

    missing_edges = np.diff(np.concatenate(([0], missing.astype(int), [0])))
    # 1 = start, -1 = after end

    gap_starts = np.where(missing_edges == 1)[0]
    gap_ends = np.where(missing_edges == -1)[0]

    for gap_number in range(len(gap_starts)):

        start = gap_starts[gap_number]
        end = gap_ends[gap_number]

        gap_length = end - start

        if gap_length > MAX_GAP: continue

        before, after = [], []

        frame = start - 1
        while len(before) < N_FIT and frame >= 0 and not missing[frame]:
            before.append(frame)
            frame -= 1
        
        frame = end
        while len(after) < N_FIT and frame < len(x) and not missing[frame]:
            after.append(frame)
            frame += 1
        
        # too few
        if len(before) < 3 or len(after) < 3: continue
    
        before, after = np.array(before), np.array(after)

        gap_frames = np.arange(start, end) # to be filled

        forward, backward = [
            np.column_stack([
                extrapolate(side - start, x[side], gap_frames - start, 1),
                extrapolate(side - start, y[side], gap_frames - start, 2),
            ])
            for side in (before, after)
        ]

        distance = np.linalg.norm(forward - backward, axis=1) # dist b/w preds
        
        # forward up to min dist and then switch
        switch = np.argmin(distance)

        path = np.vstack([forward[:switch + 1], backward[switch + 1:]])

        x[start:end], y[start:end] = path[:, 0], path[:, 1]
    
    return x, y, missing

def build_features_v2(context, fps):
    balls = [c.get("ball", {}) for c in context]
    df = pd.DataFrame({
        "x_px": np.array([b.get("x_px") for b in balls], dtype=float),
        "y_px": np.array([b.get("y_px") for b in balls], dtype=float),
    })
    df["is_missing"] = (df["x_px"].isna() | df["y_px"].isna()).astype(int)

    scale = get_scale(context[0]["court"]["points"])
    df["x_px"] /= scale
    df["y_px"] /= scale

    x, y, missing = fill_gaps_two_sided(df)

    df["x_px"], df["y_px"], df["is_missing"] = x, y, 0
    motion = calculate_motion_metrics(df, fps=fps)
    motion["is_missing"] = missing.astype(int)
    motion["x_scaled"], motion["y_scaled"] = x, y

    return motion[FEATURE_COLS_V2]