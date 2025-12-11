# Screen Settings
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 800
PIXELS_PER_METER = 4  # Zoom level
FPS = 10  # Reduced for clearer observation of car interactions

# Colors (R, G, B)
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GREY = (50, 50, 50)
RED = (255, 50, 50)
GREEN = (50, 255, 50)
YELLOW = (255, 215, 0)
BLUE = (50, 50, 255)

# Road Colors
ASPHALT = (40, 40, 40)  # Dark gray for road surface
ROAD_MARKING = (255, 255, 255)  # White for lane markings
ROAD_EDGE = (60, 60, 60)  # Slightly lighter for road edges
INTERSECTION_AREA = (30, 30, 30)  # Darker for intersection
CAR_COLOR = (100, 150, 255)  # Blue for moving cars
CAR_STOPPED = (255, 100, 100)  # Red for stopped cars
CAR_SLOW = (255, 200, 100)  # Orange for slow cars

# Physics Constants
DT = 0.1  # Simulation Step (s)
LANE_WIDTH = 4.0  # Meters
MAX_SPEED = 7.0  # m/s (~32 km/h, realistic city intersection speed)
CAR_LENGTH = 5.0  # Meters

# Vehicle Speed Configuration
MIN_SPAWN_SPEED = 5.5  # Minimum spawn speed (m/s)
MAX_SPAWN_SPEED = 7.0  # Maximum spawn speed (m/s) - matches MAX_SPEED

# IDM Car Following Model
IDM_A = 1.5  # Max Accel (m/s²) - realistic car acceleration
IDM_B = 2.5  # Max Decel (m/s²) - realistic car deceleration
IDM_T = 1.0  # Time Headway (s)
IDM_S0 = 2.0  # Min Gap (m)
IDM_DELTA = 4.0  # Exponent

# Reward System Configuration
REWARD_QUEUE_WEIGHT = 0.1  # Weight for queue length penalty (per-step, not per-tick)
REWARD_DELAY_WEIGHT = 1.0  # Weight for delay change reward
REWARD_USE_HYBRID = True  # Use hybrid reward (queue + delay change)

# Throughput Reward Configuration
REWARD_THROUGHPUT_WEIGHT = 0.5  # Reward per vehicle that successfully exits

# Efficiency Bonus Configuration
REWARD_EFFICIENCY_BONUS = 1.0  # Bonus when all queues are within acceptable limits

# Queue Constraints Configuration
MIN_QUEUE_PER_LANE = 0  # Minimum acceptable queue (can be 0)
MAX_QUEUE_PER_LANE = 3  # Maximum acceptable queue per lane
REWARD_QUEUE_VIOLATION_PENALTY = 1.0  # Penalty when queue exceeds max (per-step)

# Phase Timing Configuration
MIN_GREEN_TIME = 5.0  # Minimum green time in seconds (safety requirement)
MAX_GREEN_TIME = 60.0  # Maximum green time in seconds (prevents starvation)
IDEAL_GREEN_TIME = 15.0  # Ideal green time window in seconds
REWARD_PHASE_TIMING_WEIGHT = 0.5  # Weight for phase timing reward
REWARD_PHASE_TIMING_BASE = (
  0.5  # Base reward for staying in ideal window (increased from 0.1)
)
REWARD_EARLY_SWITCH_PENALTY = 2.0  # Penalty for switching before MIN_GREEN_TIME
REWARD_LONG_GREEN_PENALTY = (
  0.1  # Penalty per second for keeping green too long (when no traffic)
)

# Scenario-Specific Rewards
REWARD_COORDINATION_WEIGHT = 0.1  # Reward per vehicle on arterial road (Scenario B)
REWARD_GRIDLOCK_PENALTY = 5.0  # Penalty for gridlock detection (Scenario C)
