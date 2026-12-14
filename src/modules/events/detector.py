import numpy as np
import joblib
from tensorflow.keras.models import load_model
from utils.consts import COURT_LENGTH, COURT_WIDTH
from utils.event_features_v2 import build_features_v2

# percent of margin around court to be considered valid bounce (filter some false positives)
BOUNCE_Y_PCT_MARGIN = 30
BOUNCE_X_PCT_MARGIN = 50

class EventDetector:
    window_size = 21
    FEATURE_COLS = [
        "x", "y", "is_missing", "vx", "vy", "ax", "ay",
        "speed", "accel", "angle", "delta_angle",
    ]

    def __init__(self, fps, version, filter_consecutive_hits):
        self.model = load_model(f'src/models/bilstm_event_classifier_small_v{version}.keras')
        self.scaler = joblib.load(f'src/models/feature_scaler_small_v{version}.pkl')
        self.predictions_cache = None
        self.DUPLICATE_HIT_WINDOW = fps // 3
        self.version = version
        self.fps = fps
        self.filter_consecutive_hits = filter_consecutive_hits

    def process(self, _frames, frame_id, context):
        if self.predictions_cache is None:
            self._run_sequence_inference(context) # run once for clip

        return {"event": self.predictions_cache[frame_id]} # populate per frame

    def _run_sequence_inference(self, context):
        n_total = len(context)

        if self.version == 2:
            X_raw = build_features_v2(context, self.fps)
        else:
            feature_list = []
            for frame_ctx in context:
                ball = frame_ctx.get("ball", {})

                row = [
                    float(ball.get(feat)) if ball.get(feat) is not None else 0.0 for feat in self.FEATURE_COLS
                ]
                feature_list.append(row)

            X_raw = np.array(feature_list, dtype=np.float32)

        X_scaled = self.scaler.transform(X_raw)
        # TODO: try filtering events where |z| for x/y > 4
        X_scaled = np.nan_to_num(X_scaled, nan=0.0)

        prob_sum = np.zeros((n_total, 3), dtype=np.float64)
        overlap_count = np.zeros(n_total, dtype=np.float64)

        # clip too short
        if n_total < self.window_size:
            pad_len = self.window_size - n_total

            X_padded = np.pad(
                X_scaled, ((0, pad_len), (0, 0)), mode="constant", constant_values=0.0
            )

            batch_input = np.expand_dims(X_padded, axis=0)
            preds = self.model.predict(batch_input, verbose=0)[0][:n_total]

            prob_sum += preds
            overlap_count += 1
        else:
            starts = list(range(0, n_total - self.window_size + 1, 1))
            X_windows = np.stack([X_scaled[s : s + self.window_size] for s in starts])
            preds = self.model.predict(X_windows, verbose=0)

            for w_i, s in enumerate(starts):
                prob_sum[s : s + self.window_size] += preds[w_i]
                overlap_count[s : s + self.window_size] += 1

        overlap_count[overlap_count == 0] = 1
        avg_probs = prob_sum / overlap_count[:, None]
        predicted_status = np.argmax(avg_probs, axis=1)

        accepted_hits = self._filter_events(predicted_status, avg_probs, 1)
        accepted_bounces = self._filter_events(predicted_status, avg_probs, 2)

        self.predictions_cache = []
        for frame in range(n_total):
            is_hit = accepted_hits[frame]
            is_bounce = accepted_bounces[frame]
            
            event = {
                "status": int(predicted_status[frame]), # 0=none, 1=hit, 2=bounce
                "no_event_prob": float(avg_probs[frame][0]),

                "hit_prob": float(avg_probs[frame][1]),
                "is_hit": is_hit,

                "bounce_prob": float(avg_probs[frame][2]),
                "is_bounce": is_bounce,
                "bounce_coord_pct": None,
                "bounce_coord_m": None
            }

            if is_bounce:
                ball = context[frame].get("ball", {})

                bx = ball.get("x")
                by = ball.get("y")

                if bx is not None and by is not None:
                    x_pct = float(bx) / COURT_WIDTH * 100
                    y_pct = float(by) / COURT_LENGTH * 100

                    # filter unreasonable bounces (likely false positives not on ground plane)
                    in_bounds = -BOUNCE_X_PCT_MARGIN <= x_pct <= 100 + BOUNCE_X_PCT_MARGIN and -BOUNCE_Y_PCT_MARGIN <= y_pct <= 100 + BOUNCE_Y_PCT_MARGIN
                    if in_bounds:
                        event["bounce_coord_pct"] = (x_pct, y_pct)
                        event["bounce_coord_m"] = (bx, by)
                    else:
                        event["is_bounce"] = False

            self.predictions_cache.append(event)
                
    # keep only highest probability event in contiguous frames
    def _filter_events(self, predicted_status, avg_probs, target_class):
        n = len(predicted_status)
        accepted = np.zeros(n, dtype=bool)

        i = 0
        while i < n:
            if predicted_status[i] != target_class:
                i += 1
                continue

            # contiguous event segments
            j = i
            while j + 1 < n and predicted_status[j + 1] == target_class:
                j += 1

            best_idx = i + np.argmax(avg_probs[i : j + 1, target_class])
            accepted[best_idx] = True
            i = j + 1

        if target_class != 1 or self.filter_consecutive_hits: return accepted

        # filter duplicate hits
        hit_indices = np.where(accepted)[0]

        if len(hit_indices) > 1:
            filtered_hits = [hit_indices[0]]

            for idx in hit_indices[1:]:
                if idx - filtered_hits[-1] > self.DUPLICATE_HIT_WINDOW:
                    filtered_hits.append(idx)

            accepted[:] = False
            accepted[filtered_hits] = True

        return accepted
