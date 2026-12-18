"""Cypher DDL and schema context string for the Garmin graph."""

SCHEMA_DESCRIPTION = """
Graph Schema for Garmin Analytics Agent (distances in miles, pace in min/mile, elevation in feet)

NODE LABELS:
-----------
(:Activity {
  id: String,                  -- Unique Garmin activity ID
  start_time: String,          -- ISO datetime string (local time)
  activity_type: String,       -- "running" | "cycling" | "swimming" | "strength_training"
  distance_mi: Float,          -- Distance in miles
  duration_s: Float,           -- Duration in seconds
  avg_pace_min_mile: Float,    -- Average pace in min/mile (running/cycling)
  best_pace_min_mile: Float,   -- Best pace in min/mile
  avg_hr: Integer,             -- Average heart rate (bpm)
  max_hr: Integer,             -- Max heart rate (bpm)
  avg_cadence: Integer,        -- Average cadence (steps/min for running, rpm for cycling)
  elevation_gain_ft: Float,    -- Elevation gain in feet
  training_load: Float,        -- Garmin training load score
  aerobic_effect: Float,       -- Aerobic training effect (0-5 scale)
  calories: Integer,           -- Active calories burned
  vo2_max: Float               -- Estimated VO2 max at time of activity
})

(:TrainingWeek {
  week_start: String,          -- ISO date string (Monday of the week)
  total_distance_mi: Float,    -- Total distance in miles for the week
  total_duration_s: Float,     -- Total time in seconds
  total_training_load: Float,  -- Sum of training loads
  num_activities: Integer,     -- Number of activities
  avg_vo2_max: Float           -- Average VO2 max across activities with readings
})

(:PersonalRecord {
  distance_label: String,      -- "5K", "10K", "Half Marathon", "Marathon", "1 Mile", etc.
  best_time_s: Float,          -- Best time in seconds
  achieved_on: String,         -- ISO date string
  activity_id: String          -- ID of the activity where PR was set
})

(:VO2MaxSnapshot {
  date: String,                -- ISO date string
  value: Float                 -- VO2 max value
})

(:RestPeriod {
  start_date: String,          -- ISO date string
  end_date: String,            -- ISO date string
  duration_days: Integer       -- Number of days without activity
})

(:Split {
  id: String,                      -- "{activity_id}_lap_{index}"
  lap_index: Integer,              -- 0-based lap number within the activity
  distance_mi: Float,              -- Lap distance in miles
  duration_s: Float,               -- Lap duration in seconds
  avg_pace_min_mile: Float,        -- Average pace in min/mile
  best_pace_min_mile: Float,       -- Best pace in min/mile during lap
  avg_hr: Integer,                 -- Average heart rate (bpm)
  max_hr: Integer,                 -- Max heart rate (bpm)
  avg_cadence: Integer,            -- Average cadence (steps/min)
  elevation_gain_ft: Float,        -- Elevation gain in feet
  stride_length_cm: Float,         -- Average stride length in centimeters
  vertical_oscillation_cm: Float,  -- Vertical oscillation in cm
  vertical_ratio: Float,           -- Vertical oscillation / stride length (%)
  ground_contact_time_ms: Float,   -- Ground contact time in milliseconds
  avg_power_w: Integer,            -- Average running power in watts
  max_power_w: Integer             -- Max running power in watts
})

RELATIONSHIPS:
--------------
(:Activity)-[:BELONGS_TO_WEEK]->(:TrainingWeek)
(:Activity)-[:HAS_SPLIT]->(:Split)
(:Activity)-[:ACHIEVED_PR]->(:PersonalRecord)
(:TrainingWeek)-[:FOLLOWED_BY]->(:TrainingWeek)
(:Activity)-[:PRECEDED_BY]->(:RestPeriod)
(:VO2MaxSnapshot)-[:RECORDED_AFTER]->(:Activity)
(:Activity)-[:SIMILAR_EFFORT_TO]->(:Activity)   -- computed similarity edge

EXAMPLE QUERIES:
----------------
// Weekly training load over time
MATCH (w:TrainingWeek)
RETURN w.week_start, w.total_distance_mi, w.total_training_load
ORDER BY w.week_start

// Activities after a rest period
MATCH (rest:RestPeriod)<-[:PRECEDED_BY]-(a:Activity)
WHERE rest.duration_days >= 2
RETURN rest.duration_days, a.avg_pace_min_mile, a.avg_hr
ORDER BY rest.end_date DESC

// 4 weeks leading up to a PR
MATCH (pr:PersonalRecord {distance_label: "5K"})
MATCH (a:Activity)-[:BELONGS_TO_WEEK]->(w:TrainingWeek)
WHERE w.week_start >= pr.achieved_on AND w.week_start < pr.achieved_on
RETURN w.week_start, collect(a.distance_mi), sum(a.training_load)
ORDER BY w.week_start

// VO2 max trend over time
MATCH (v:VO2MaxSnapshot)
RETURN v.date, v.value
ORDER BY v.date

// Running efficiency: pace vs cadence correlation
MATCH (a:Activity {activity_type: "running"})
WHERE a.avg_pace_min_mile IS NOT NULL AND a.avg_cadence IS NOT NULL
RETURN a.start_time, a.avg_pace_min_mile, a.avg_cadence, a.avg_hr
ORDER BY a.start_time
"""


# Cypher to create indexes for performance (Neo4j syntax)
INDEX_QUERIES = [
    "CREATE INDEX activity_id IF NOT EXISTS FOR (a:Activity) ON (a.id)",
    "CREATE INDEX activity_start_time IF NOT EXISTS FOR (a:Activity) ON (a.start_time)",
    "CREATE INDEX activity_type IF NOT EXISTS FOR (a:Activity) ON (a.activity_type)",
    "CREATE INDEX training_week IF NOT EXISTS FOR (w:TrainingWeek) ON (w.week_start)",
    "CREATE INDEX pr_distance IF NOT EXISTS FOR (p:PersonalRecord) ON (p.distance_label)",
    "CREATE INDEX vo2max_date IF NOT EXISTS FOR (v:VO2MaxSnapshot) ON (v.date)",
    "CREATE INDEX split_id IF NOT EXISTS FOR (s:Split) ON (s.id)",
]
