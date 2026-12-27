# Scoutline (tennis tactical analysis)

|                                             Outdoor recording                                              |                                         Broadcast footage                                          |
| :--------------------------------------------------------------------------------------------------------: | :------------------------------------------------------------------------------------------------: |
| ![Outdoor recording demo](https://github.com/user-attachments/assets/ed6ff1c5-d4a7-4bfc-a153-2ffa375deacf) | ![Broadcast demo](https://github.com/user-attachments/assets/f77834c1-4fc1-4179-bacd-e7557201b541) |
|              https://github.com/user-attachments/assets/ae13a491-8512-447b-b346-0cca9affc556               |          https://github.com/user-attachments/assets/5ab64344-023a-474a-b855-546021177623           |

Scoutline is an AI tennis tactical analysis system that processes rally and match footage to generate tactical suggestions for a given player. Using a PostgreSQL database (Supabase) and a multi-agent LLM system, it can find long-term strengths, weaknesses, and opportunities for players and their opponents.

## Problem

Scoutline aims to address the following problems:

1. Coaching can be expensive and is not feasible for everyone.
2. By manually analyzing your matches, you can miss long-term trends, and it is time-consuming
3. Existing systems can analyze match statistics (e.g., heatmaps, error rates, etc.) but not give more complex tactical suggestions.

## Pipeline and challenges

There are 3 main parts:

1. [Perception](#perception) - the raw footage is processed (e.g., court detection, ball/player tracking, event classification).
2. [Database](#database) - the data from part 1 is stored in a PostgreSQL database for later querying.
3. [Tactical analysis](#tactical-analysis) - several pre-written queries are run on the database for a player to get a preliminary report, which is then summarized by an LLM. Then, the user can ask more specific questions on the player, and a multi-agent LLM system queries the database to find the answer.

### Perception

<figure>
  <img width="2500" height="1213" alt="Scoutline perception diagram" src="https://github.com/user-attachments/assets/f10589cd-ee93-41c4-b066-cd07e4b32aa6" />
  <figcaption>Perception overview diagram</figcaption>
</figure>

This is the main part of the system, which processes the video to extract all the relevant event data. The frame-by-frame perception outputs are also used to create the annotated video.

Running perception on a video: `run src/app.py <flags/arguments>`

|                          Flag/argument                          |                                                      Description                                                      | Default value (if optional) |
| :-------------------------------------------------------------: | :-------------------------------------------------------------------------------------------------------------------: | :-------------------------: |
|                        `--video <path>`                         |                                             Path to the video to process                                              |      `assets/clip.mp4`      |
|                       `--context <path>`                        | Path to the json file of an existing context file for the video, so that it is used instead of reprocessing the video |             N/A             |
|                      `--start-pass <idx>`                       |                        Index of the processing pass to start with or "full" to skip all passes                        |             `0`             |
|                 `--persist` (or `--no-persist`)                 |                                  Whether to persist the processed video to Supabase                                   |           `true`            |
|       `--broadcast-scoring` (or `--no-broadcast-scoring`)       | Whether to use broadcast scoring, which infers the winner of the point if the clip is cut off before a second bounce  |           `false`           |
|                           `--far-id`                            |                                      UUID of the far player (generated if None)                                       |           `None`            |
|                           `--near-id`                           |                                      UUID of the near player (generated if None)                                      |           `None`            |
|                          `--far-name`                           |                                                Name of the far player                                                 |       `"Far Player"`        |
|                          `--near-name`                          |                                                Name of the near player                                                |       `"Near Player"`       |
|                       `--far-handedness`                        |                                   Handedness of the far player ("right" \| "left")                                    |           `None`            |
|                       `--near-handedness`                       |                                   Handedness of the near player ("right" \| "left")                                   |           `None`            |
|                          `--ball-only`                          |                                Whether to process only the ball for annotation/testing                                |           `false`           |
|              `--event-detector-version <version>`               |                          Which version of the event detector to use: v1 or v2 (recommended)                           |             `2`             |
| `--filter-consecutive-hits` (or `--no-filter-consecutive-hits`) |           Whether to keep only the first of consecutive hit of a player, regardless of the gap between them           |           `true`            |

**1. Court detection**

The goal is to find some reference points of the court to create a homography that can map pixel coordinates of points on the ground (player feet and ball bounces) to coordinates on the court.

Approach:

1. Using the Segment Anything Model (SAM), isolate the region of interest including the tennis court (assumed to be somewhat centered)
    1. Create a convex hull mask on the segmented region to avoid missing line pixels
2. Emphasize small, bright features using the top-hat trnasform, preserving lines but removing noise/larger background regions
3. Estimate line positions using canny edge detection on the line mask and Hough Transform
4. Split lines into horizontal and vertical
5. Group lines into clusters, combining multiple segments of the same line into a single cluster and fitting a line through the cluster
6. Filter unreasonable clusters, including those that meet the following conditions:
    1. Shorter than a percentage of the longest line cluster (60% for vertical lines and 40% for horizontal lines)
    2. Vertical lines that intersect with the baseline outside of the frame (full court is assumed to be in view)
7. Select the vertical line furthest left and right (the two sidelines), as well as the two lowest horizontal lines (near baseline and service line)
8. Get the intersections of those lines to create the homography

**Challenges & iterations:**

_Noisy backgrounds:_ When initially only using a white pixel mask on the raw frame, noisy (e.g., the sky, stands, etc.) would be part of the line mask and become noisy lines that made the court inaccurate. Using SAM helped by isolating the region of interest, while the top-hat transform removed more of the leftover noise.

_Line segments:_ Even after tuning the parameters, Probabilistic Hough Transform detected many segments of a single line. Clustering the lines and then fitting a single one through them mitigated this issue. The line filtering rules also help exclude incorrect clusters.

_Far-baseline detection:_ Since the far baseline is often far less visible, it was often missed in the mask or Hough Transform. Therefore, instead of relying on the two baseline, the court detection uses the two nearest horizontal lines, which are assumed to be the near baseline and service line. Either way, the homography can be found using the four intersection points. Using the service line to calibrate the court can make it slightly less reliable than using accurate detections of both baselines, but considering that the service line is detected much more reliably and accurately, I found it to be much more reliable overall.

_Adjacent courts:_ Footage with multiple courts in view led to completely wrong detections, since those lines were used as sidelines. Therefore, vertical lines from nearby courts (which often passed the other filter rules) are removed if they do not intersect with the baseline within the frame. This works because it is assumed that the full court (including doubles alleys) is in view.

**2. Player detection**

The goal is to detect and track the two players while filtering spectators, umpires, etc.

Approach:

1. Track players using the medium-sized YOLOv8 model (needed to score each track to then filter them)
2. Score each track based on proximity to the court, percentage of frames with detections and bounding box movement (0.45, 0.3, 0.25 weights respectively)
3. For each frame, selects the best track on either side of the court and fills gaps

**Challenges & iterations:**

_Missing far player detection:_ The smaller YOLOv8 model failed to detect far players on lower-resolution footage. Using a larger model solved this.

_Non-player detections:_ Umpires, spectators, etc. were also often detected. Initially, bounding boxes were detected individually in each frame and filtered by size or proximity to the center, but this often still failed for umpires. Therefore, it was updated to track players in order to also take into account their movement, occlusion, and proximity across frames, which generally prevents edge cases where others are selected as the players.

**3. Ball detection/tracking**

The goal is to detect the tennis ball when visible or temporarily occluded.

Approach:

1. Use TrackNet (a CNN for small ball detection, outputting a heatmap with 3 consecutive frames) to generate the heatmap
2. Use Hough Transform on the heatmap to fit circles, and get the maximum probability within that mask as the confidence for the given candidate
3. In a second pass, use dynamic programming ([Viterbi-style algorithm](https://en.wikipedia.org/wiki/Viterbi_algorithm)) to select the best path through those candidates using detection confidence, proximity between frames, and movement thresholds.
    1. For each frame, selects the best candidate (or none) to minimize the total cost of detection (confidence) + distance
    2. For each frame, tracks the minimum total cost to reach it (and backpointers needed to reconstruct it)
    3. Accounts for missing ball detections by maintaining the last observed ball position while filtering transitions that exceed movement constraints
    4. Select the final path that has the lowest cost at the end

**Challenges & iterations:**

_Poor detection on self-recorded footage:_ partly due to the orientation of the footage (and resulting size of the ball) and because the model was trained on broadcast-style frames while being run on frames in a different distribution, the detections were very noisy, with many false positives. The dynamic programming algorithm and increasing the input resolution mitigated this issue by increasing the size of the ball and filtering out most false positives.

**4. Event detector**

The goal is to classify frames as no event, hit, or bounce using the tracked ball. The BiLSTM model was trained part of the TrackNet dataset and some manually-annotated data from my own footage.

Approach:

1. Using a custom-trained BiLSTM event classifier model over 21-frame windows with features for x/y position, velocity, and acceleration; speed; acceleration magnitude; angle; delta angle; and is_missing, average the event probabilities
    1. Since fence-mounted clips often have more missing detections than broadcast clips (lower angle results in more player occlusion), the gaps are filled with two-sided polynomial extrapolation, which is meant to preserve the sharp directional changes at hit/bounce events. This pre-processing helped significantly when retraining the BiLSTM model on the combined TrackNet and self-annotated recordings.
3. Select the event based on the probabilities, and keep only the event with the highest probability if multiple contiguous frames have the same event.
4. Filter duplicate hits within a certain window of frames.

**Challenges & iterations:**

_Class imbalance:_ Since hit and bounce events are so rare compared to no event, the model initially became biased toward the majority class. This was mitigated by weighing bounce and hits more than no-event, smoothing target labels around the ground truth event frames with a Gaussian distribution, and using a set of 11 ball positioning and kinematics features.

_Sound incorporation:_ The BiLSTM model is only trained on the previously-listed position/movement features, but incorporating audio could further improve accuracy, especially on occluded events. However, more data would need to be collected (or synthetically generated) with background noise, noise from adjacent courts, etc. to ensure it is robust to recordings that are less clean.

**5. Shot metric estimation**

The goal is to estimate metrics and other information about shots, including stroke type, shot speed, and shot height.

Approach:

1. Use player bounding boxes, player handedness, ball coordinates at hit events, and their relative position to classify stroke type. If the ball did not bounce before being hit, it's a volley (either forehand or backhand) or overhead. If it's before a point starts, an overhead is a serve.
    1. While this simple approach appears accurate on the tested clips for classifying forehands, backhands, forehand volleys, backhand volleys, overheads, and serves, it cannot distinguish between slice and topspin shots. This would require pose estimation or tracking the player's racket, and then using a temporal classification model.
    2. This is an area for future work, and traditional pose estimation can struggle with the far player, who can be very small and low-resolution.
2. For shot speed: use the distance between the ball when hit (using the hitting player's feet as an approximate court coordinate) and its subsequent event coordinates (either the ball bounce coordinates or opponent's feet coordinates), combined with the height of the ball at those two events and the time between them to estimate speed assuming linear drag.
3. For shot height: use the time between the two events and heights at the two events to estimate the shot's height, also assuming linear drag.

### Database

<figure>
  <img width="2255" height="1131" alt="supabase-schema-uvottnjeonmqkfxuxffk" src="https://github.com/user-attachments/assets/78da4e94-3eac-4ec1-b49a-2638b41eb9cf" />
  <figcaption>DB schema</figcaption>
</figure>

Extracted data is stored in the following tables (as shown in the schema above):

- Players - includes names and handedness
- Clips - used to associate points to their clips and know when they were recorded (can be used for trends over time or stats in a period)
- Points - general information on players, clip, and winner/server
- Events - most granular data at hit and bounce events, including ball/player positions, event information, shot metrics (speed, height, type) for more complex queries

Currently uses [Supabase](http://supabase.com/) but can be extended to other platforms with minimal changes.

### Tactical analysis

<img width="2500" height="1213" alt="Scoutline tactical analysis diagram" src="https://github.com/user-attachments/assets/cfe5ccb2-8520-446a-9955-c6ef7fb6fdf5" />

**Report generation:**

1. A set of pre-written queries are run for a given user. For example, there are queries on error rates by stroke, success rate by sequence of shot placements, impact of shot depth/height/speed on error rate, etc.
2. An LLM synthesizes the generated query into a more concise analysis, including strengths, weaknesses, an action plan for the player being analyzed, and an action plan for the opponents of that player.
3. The report includes notes on low samples, and the summarizer is designed to highlight confidence in statistics/insights and sample sizes.

**Question answering:**

The goal is to let users ask more personalized and complex questions beyond what is in the report.

Process:

1. The user's prompt (or multi-turn chat history), the DB schema, and the set of pre-written queries are used by the planner to generate a JSON-formatted plan of queries needed to answer the question, including using the pre-written queries or new ones (with descriptions)
2. If it is possible to answer, the plan is executed by generating a SQL query with the generator agent
3. If the SQL fails validation, the error is provided as feedback to the generator until it becomes valid or reaches a retry limit
4. Then, the query verifier checks the SQL correctness based on the requested data, query, and results. The output is in JSON format and includes an explanation if it is wrong. If wrong, the generator will retry with the given explanation
5. If it is correct, the query is executed, and the data is provided to a sufficiency-checker agent, which verifies whether there is enough data to answer the original question. If not sufficient, the explanation of what is missing is provided to the query planner, which repeats until it is sufficient or max retries are reached
6. Finally, the synthesizer condenses the data into an answer, noting uncertainty in the data, low sample sizes, etc.

## Limitations & future improvements

Various limitations remain in Scoutline, including the following.

_No real-time performance:_ The system does not run in real-time. It currently relies on various passes and is slower than real-time. This means that it currently can only work by uploading pre-recorded match footage.

- **Future improvement:** Updating perception to run in real-time would allow the system to give players suggestions during the game and answer questions, which would make it even more like an interactive coach.

_Limited real-world testing diversity:_ Testing has been performed on an indoor and outdoor hard court. It has also been tested on the [TrackNet](https://www.kaggle.com/datasets/sofuskonglevoll/tracknet-tennis/data) dataset, which includes grass, clay, and hard courts (including a few non-professional clips). However, evaluating the system on a greater variety of locations and conditions would help verify its reliability

_Stroke classification:_ As discussed previously, the system currently does not differentiate between slice and topspin shots, since it only uses the relative position of the ball and player bounding box.

- **Future improvements:** Implementing pose estimation or racket detection and a classification model (or simply heuristics) on that temporal data to classify strokes by spin

_Camera orientation and assumptions:_ The camera is assumed to be mounted behind the baseline with the full court visible. It is also expected to be fixed, since court detection is only performed once.

- **Future improvements:** Improve support for different camera angles/coverage (including only singles court fully visible) and run court detection more frequently in case the orientation changes

_Only for singles:_ The system currently only works for singles and does not take into account doubles rallies/matches. Future iterations could track all 4 players, store clips as doubles/singles, update the event table to accommodate added context, and update queries for doubles tactical analysis.

_Tactical analysis:_ The analysis depends on the amount of data available. While the system notes uncertainty and low samples, it can still cause metrics to be skewed. Additionally, despite multiple planning and verification steps, the tactical insights may not always be fully accurate, might misinterpret data, or could draw unsupported conclusions.
