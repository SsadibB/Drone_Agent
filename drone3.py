import tkinter as tk
import time
import math
import random
from collections import deque
import heapq
from PIL import Image, ImageTk
import os

################################################################################
# 1. ENVIRONMENT AND DRONE CLASSES
################################################################################

class DroneEnvironment:
    """
    The DroneEnvironment class represents a 2D grid-based environment.
    Each cell in the grid can be free (0) or an obstacle/no-fly zone (1).
    The environment also manages start and goal positions for the drone.
    """
    def __init__(self, rows=20, cols=20, obstacle_density=0.2):
        self.rows = rows
        self.cols = cols
        self.obstacle_density = obstacle_density
        self.grid = [[0 for _ in range(cols)] for _ in range(rows)]
        self.start = None
        self.goal = None
        self.path = []
        self.visited_nodes = set()

    def generate_random_environment(self):
        """
        Generate a random environment with obstacles based on obstacle_density.
        Also sets random start and goal positions where there are no obstacles.
        """
        self.grid = [[0 for _ in range(self.cols)] for _ in range(self.rows)]

        for r in range(self.rows):
            for c in range(self.cols):
                if random.random() < self.obstacle_density:
                    self.grid[r][c] = 1

        # Set random start
        while True:
            start_row, start_col = random.randint(0, self.rows - 1), random.randint(0, self.cols - 1)
            if self.grid[start_row][start_col] == 0:
                self.start = (start_row, start_col)
                break

        # Set random goal
        while True:
            goal_row, goal_col = random.randint(0, self.rows - 1), random.randint(0, self.cols - 1)
            if self.grid[goal_row][goal_col] == 0 and (goal_row, goal_col) != self.start:
                self.goal = (goal_row, goal_col)
                break

    def set_obstacle(self, row, col, is_obstacle=True):
        """
        Set or clear an obstacle at the specified position in the grid.
        If is_obstacle is True, the cell becomes an obstacle (1).
        Otherwise, it becomes free (0).
        """
        if 0 <= row < self.rows and 0 <= col < self.cols:
            self.grid[row][col] = 1 if is_obstacle else 0

    def set_start(self, row, col):
        """
        Set the drone's start position if the cell is within bounds and is free.
        Returns True if successful, False otherwise.
        """
        if 0 <= row < self.rows and 0 <= col < self.cols and self.grid[row][col] == 0:
            self.start = (row, col)
            return True
        return False

    def set_goal(self, row, col):
        """
        Set the drone's goal position if the cell is within bounds and is free.
        Returns True if successful, False otherwise.
        """
        if 0 <= row < self.rows and 0 <= col < self.cols and self.grid[row][col] == 0:
            self.goal = (row, col)
            return True
        return False

    def is_valid_position(self, row, col):
        """
        Check if the position is valid (within grid bounds and not an obstacle).
        """
        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
            and self.grid[row][col] == 0
        )

    def get_neighbors(self, position):
        """
        Get valid 4-direction neighbors (up, right, down, left) for the given position.
        """
        row, col = position
        neighbors = []
        for dr, dc in [(-1, 0), (0, 1), (1, 0), (0, -1)]:
            nr, nc = row + dr, col + dc
            if self.is_valid_position(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def get_diagonal_neighbors(self, position):
        """
        Get valid diagonal neighbors (top-left, top-right, bottom-left, bottom-right).
        """
        row, col = position
        neighbors = []
        for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
            nr, nc = row + dr, col + dc
            if self.is_valid_position(nr, nc):
                neighbors.append((nr, nc))
        return neighbors

    def manhattan_distance(self, pos1, pos2):
        """
        Compute the Manhattan distance between two positions (row, col).
        """
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])

    def euclidean_distance(self, pos1, pos2):
        """
        Compute the Euclidean distance between two positions (row, col).
        """
        return math.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)


class DronePathPlanner:
    """
    The DronePathPlanner class provides pathfinding algorithms for the drone.
    Includes Iterative Deepening DFS, with utility to reset search stats.
    """
    def __init__(self, environment):
        self.environment = environment
        self.max_nodes_expanded = 0

    def reset_search_stats(self):
        """
        Reset search-related statistics like visited nodes and max nodes expanded.
        """
        self.environment.visited_nodes = set()
        self.max_nodes_expanded = 0

    def dfs_limited(self, start, goal, max_depth, path=None, depth=0):
        """
        A depth-limited DFS search, used internally by iterative_deepening_dfs.
        Returns a path if one is found, otherwise None.
        """
        if path is None:
            path = [start]

        # Check if goal is reached
        if start == goal:
            return path

        # If depth limit is reached, stop
        if depth >= max_depth:
            return None

        # Mark current node as visited
        self.environment.visited_nodes.add(start)

        # Track max expansions
        if len(self.environment.visited_nodes) > self.max_nodes_expanded:
            self.max_nodes_expanded = len(self.environment.visited_nodes)

        # Sort neighbors by Manhattan distance for a bit of heuristic help
        neighbors = self.environment.get_neighbors(start)
        neighbors.sort(key=lambda pos: self.environment.manhattan_distance(pos, goal))

        for neighbor in neighbors:
            if neighbor not in path:
                result = self.dfs_limited(neighbor, goal, max_depth, path + [neighbor], depth + 1)
                if result:
                    return result
        return None

    def iterative_deepening_dfs(self, start, goal, max_depth=100):
        """
        Iterative Deepening DFS algorithm that repeatedly deepens the search
        limit until a path is found or max_depth is reached.
        """
        self.reset_search_stats()

        for depth in range(1, max_depth + 1):
            self.environment.visited_nodes = set()
            result = self.dfs_limited(start, goal, depth)
            if result:
                self.environment.path = result
                return result
        return None


################################################################################
# 2. EXTENSIONS: ADDITIONAL PATHFINDING ALGORITHMS (BFS, A*, GREEDY SEARCH)
################################################################################

class ExtendedDronePathPlanner(DronePathPlanner):
    """
    Extended drone path planner with additional algorithms:
    - BFS
    - A* Search
    - Greedy Best-First Search
    """
    def __init__(self, environment):
        super().__init__(environment)

    def bfs(self, start, goal):
        """
        Breadth-First Search algorithm for pathfinding.
        Returns the path if found, otherwise None.
        """
        self.reset_search_stats()
        queue = deque()
        queue.append([start])
        self.environment.visited_nodes = set([start])

        while queue:
            path = queue.popleft()
            node = path[-1]

            # Check goal
            if node == goal:
                self.environment.path = path
                return path

            neighbors = self.environment.get_neighbors(node)
            for neighbor in neighbors:
                if neighbor not in self.environment.visited_nodes:
                    self.environment.visited_nodes.add(neighbor)
                    new_path = list(path)
                    new_path.append(neighbor)
                    queue.append(new_path)
                    if len(self.environment.visited_nodes) > self.max_nodes_expanded:
                        self.max_nodes_expanded = len(self.environment.visited_nodes)
        return None

    def a_star_search(self, start, goal):
        """
        A* search algorithm with Euclidean distance as heuristic.
        Returns the path if found, otherwise None.
        """
        self.reset_search_stats()

        # Priority queue with (f_score, path)
        # f_score = g_score + heuristic
        open_set = []

        def heuristic(pos):
            return self.environment.euclidean_distance(pos, goal)

        start_path = [start]
        # g_scores store the cost from start to this node
        g_scores = {start: 0}
        f_score = g_scores[start] + heuristic(start)
        heapq.heappush(open_set, (f_score, start_path))
        self.environment.visited_nodes.add(start)

        while open_set:
            current_f, current_path = heapq.heappop(open_set)
            current_node = current_path[-1]

            if current_node == goal:
                self.environment.path = current_path
                return current_path

            neighbors = self.environment.get_neighbors(current_node)
            for neighbor in neighbors:
                tentative_g = g_scores[current_node] + 1
                if neighbor not in g_scores or tentative_g < g_scores[neighbor]:
                    g_scores[neighbor] = tentative_g
                    new_path = current_path + [neighbor]
                    f_score_neighbor = tentative_g + heuristic(neighbor)

                    heapq.heappush(open_set, (f_score_neighbor, new_path))
                    self.environment.visited_nodes.add(neighbor)

                    if len(self.environment.visited_nodes) > self.max_nodes_expanded:
                        self.max_nodes_expanded = len(self.environment.visited_nodes)

        return None

    def greedy_best_first_search(self, start, goal):
        """
        Greedy Best-First Search using Euclidean distance to the goal as the priority.
        Returns the path if found, otherwise None.
        """
        self.reset_search_stats()
        open_set = []
        start_path = [start]

        def heuristic(pos):
            return self.environment.euclidean_distance(pos, goal)

        heapq.heappush(open_set, (heuristic(start), start_path))
        self.environment.visited_nodes.add(start)

        while open_set:
            _, current_path = heapq.heappop(open_set)
            current_node = current_path[-1]

            if current_node == goal:
                self.environment.path = current_path
                return current_path

            neighbors = self.environment.get_neighbors(current_node)
            for neighbor in neighbors:
                if neighbor not in self.environment.visited_nodes:
                    self.environment.visited_nodes.add(neighbor)
                    new_path = current_path + [neighbor]
                    heapq.heappush(open_set, (heuristic(neighbor), new_path))

                    if len(self.environment.visited_nodes) > self.max_nodes_expanded:
                        self.max_nodes_expanded = len(self.environment.visited_nodes)

        return None


################################################################################
# 3. EXTRA FEATURES: ADVANCED NO-FLY ZONES, WIND SIMULATION, MULTI-DRONE SUPPORT
################################################################################

class AdvancedDroneEnvironment(DroneEnvironment):
    """
    Extends DroneEnvironment with advanced no-fly zones, wind simulation,
    or real-time dynamic obstacles.
    """
    def __init__(self, rows=20, cols=20, obstacle_density=0.2):
        super().__init__(rows, cols, obstacle_density)
        self.wind_field = [[(0, 0) for _ in range(cols)] for _ in range(rows)]
        self.dynamic_obstacles = set()

    def generate_wind_field(self, max_strength=1.0):
        """
        Generate a random wind field (2D vector) for each cell in the grid.
        """
        for r in range(self.rows):
            for c in range(self.cols):
                # Random wind direction and magnitude
                angle = random.random() * 2 * math.pi
                strength = random.random() * max_strength
                self.wind_field[r][c] = (strength * math.cos(angle), strength * math.sin(angle))

    def add_dynamic_obstacle(self, position):
        """
        Add a dynamic obstacle (which might move with time).
        """
        if 0 <= position[0] < self.rows and 0 <= position[1] < self.cols:
            self.dynamic_obstacles.add(position)

    def move_dynamic_obstacles(self):
        """
        Move dynamic obstacles randomly.
        """
        new_positions = set()
        for (r, c) in self.dynamic_obstacles:
            # Random direction
            rr = random.choice([-1, 0, 1])
            cc = random.choice([-1, 0, 1])
            nr, nc = r + rr, c + cc
            if 0 <= nr < self.rows and 0 <= nc < self.cols and self.grid[nr][nc] == 0:
                new_positions.add((nr, nc))
            else:
                new_positions.add((r, c))
        self.dynamic_obstacles = new_positions

    def update_environment(self):
        """
        Update environment each time step (e.g., move dynamic obstacles).
        """
        self.move_dynamic_obstacles()

    def is_valid_position(self, row, col):
        """
        Check if position is valid (within bounds, not an obstacle, and not a dynamic obstacle).
        """
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            return False
        if self.grid[row][col] == 1:
            return False
        if (row, col) in self.dynamic_obstacles:
            return False
        return True


class MultiDronePathPlanner:
    """
    Demonstrates how multiple drones can be managed. Each drone has its own planner.
    """
    def __init__(self, environment, num_drones=2):
        self.environment = environment
        self.num_drones = num_drones
        self.drones = []
        for i in range(num_drones):
            self.drones.append({
                'planner': ExtendedDronePathPlanner(environment),
                'start': None,
                'goal': None,
                'path': []
            })

    def set_drone_start(self, drone_index, row, col):
        """
        Set the start position for a given drone index.
        """
        if 0 <= drone_index < self.num_drones:
            self.drones[drone_index]['start'] = (row, col)

    def set_drone_goal(self, drone_index, row, col):
        """
        Set the goal position for a given drone index.
        """
        if 0 <= drone_index < self.num_drones:
            self.drones[drone_index]['goal'] = (row, col)

    def plan_paths(self, algorithm='iddfs'):
        """
        Plan paths for all drones using the specified algorithm.
        """
        for drone in self.drones:
            if not drone['start'] or not drone['goal']:
                drone['path'] = []
                continue

            planner = drone['planner']
            env = planner.environment

            if algorithm == 'iddfs':
                path = planner.iterative_deepening_dfs(drone['start'], drone['goal'])
            elif algorithm == 'bfs':
                path = planner.bfs(drone['start'], drone['goal'])
            elif algorithm == 'astar':
                path = planner.a_star_search(drone['start'], drone['goal'])
            elif algorithm == 'greedy':
                path = planner.greedy_best_first_search(drone['start'], drone['goal'])
            else:
                path = None

            if path:
                drone['path'] = path
            else:
                drone['path'] = []

    def get_paths(self):
        """
        Return the planned paths for all drones.
        """
        return [drone['path'] for drone in self.drones]


################################################################################
# 4. SIMULATOR GUI: DRONE SIMULATOR WITH MULTI-SEARCH AND ADVANCED FEATURES
################################################################################

class DroneSimulatorGUI:
    """
    DroneSimulatorGUI is a Tkinter-based GUI that allows users to:
    - Generate or edit an environment
    - Choose multiple pathfinding algorithms
    - Visualize the drone's path with animation
    """
    def __init__(self, root, rows=20, cols=20, multi_drone=False):
        self.root = root
        self.root.title("Drone Route Planning Simulator - Extended Version")

        # Decide whether to use advanced environment or the basic one
        self.use_advanced_environment = True
        if self.use_advanced_environment:
            self.environment = AdvancedDroneEnvironment(rows, cols)
        else:
            self.environment = DroneEnvironment(rows, cols)

        # Path planners
        self.path_planner_basic = DronePathPlanner(self.environment)
        self.path_planner_extended = ExtendedDronePathPlanner(self.environment)

        # Multi-drone extension
        self.multi_drone_mode = multi_drone
        if self.multi_drone_mode:
            self.multi_drone_planner = MultiDronePathPlanner(self.environment, num_drones=2)

        # Grid display parameters
        self.cell_size = 30
        self.canvas_width = cols * self.cell_size
        self.canvas_height = rows * self.cell_size

        # Create frames
        self.main_frame = tk.Frame(root)
        self.main_frame.pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

        self.control_frame = tk.Frame(self.main_frame)
        self.control_frame.pack(side=tk.LEFT, padx=10, fill=tk.Y)

        self.canvas = tk.Canvas(
            self.main_frame,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="white"
        )
        self.canvas.pack(side=tk.RIGHT, padx=10, pady=10)

        # Animation variables
        self.drone_icon = None
        self.animation_speed = 0.1  # seconds per step
        self.animation_running = False
        self.animation_paused = False
        self.animation_path_index = 0
        self.animation_timer = None
        self.load_drone_icon()

        # Bind canvas events
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.mode = "OBSTACLE"

        # Create control widgets
        self.create_controls()

        # Initialize environment
        self.environment.generate_random_environment()
        if isinstance(self.environment, AdvancedDroneEnvironment):
            self.environment.generate_wind_field()
        self.draw_grid()

        # Additional timers for dynamic obstacles (if advanced environment)
        if isinstance(self.environment, AdvancedDroneEnvironment):
            self.update_timer = None
            self.start_dynamic_updates()

    def load_drone_icon(self):
        """
        Create a drone icon for animation - using canvas shapes if no image is available
        """
        try:
            # Try to load a drone image if exists in the current directory
            image = Image.open("drone_icon.png")
            image = image.resize((int(self.cell_size * 0.8), int(self.cell_size * 0.8)))
            self.drone_icon = ImageTk.PhotoImage(image)
        except (FileNotFoundError, IOError):
            # If image loading fails, we'll create a simple drone shape when needed
            self.drone_icon = None

    def create_drone_shape(self, x, y, size=10, color="blue"):
        """
        Create a simple drone shape on the canvas as a fallback if no image is available
        """
        # Create a simple drone shape (X with circle)
        drone_id = self.canvas.create_oval(
            x - size, y - size, 
            x + size, y + size,
            fill=color, outline="black"
        )
        # Add cross lines
        line1 = self.canvas.create_line(
            x - size * 0.7, y - size * 0.7, 
            x + size * 0.7, y + size * 0.7, 
            fill="white", width=2
        )
        line2 = self.canvas.create_line(
            x - size * 0.7, y + size * 0.7, 
            x + size * 0.7, y - size * 0.7, 
            fill="white", width=2
        )
        return [drone_id, line1, line2]  # Group the shape elements

    ############################################################################
    # 4.1. GUI CONTROL CREATION
    ############################################################################

    def create_controls(self):
        """
        Create control panels for environment editing, pathfinding, and stats display.
        """
        tk.Label(self.control_frame, text="Click Mode:").pack(anchor=tk.W, pady=(0, 5))

        self.mode_var = tk.StringVar(value="OBSTACLE")
        modes = [
            ("Place/Remove Obstacle", "OBSTACLE"),
            ("Set Start Point", "START"),
            ("Set Goal Point", "GOAL"),
        ]
        if self.multi_drone_mode:
            modes.append(("Set Drone 0 Start", "DRONE0_START"))
            modes.append(("Set Drone 0 Goal", "DRONE0_GOAL"))
            modes.append(("Set Drone 1 Start", "DRONE1_START"))
            modes.append(("Set Drone 1 Goal", "DRONE1_GOAL"))

        for text, mode in modes:
            tk.Radiobutton(
                self.control_frame,
                text=text,
                variable=self.mode_var,
                value=mode,
                command=self.update_mode
            ).pack(anchor=tk.W)

        # Grid size
        tk.Label(self.control_frame, text="\nGrid Size:").pack(anchor=tk.W, pady=(10, 5))
        size_frame = tk.Frame(self.control_frame)
        size_frame.pack(anchor=tk.W)

        tk.Label(size_frame, text="Rows:").grid(row=0, column=0)
        self.rows_var = tk.StringVar(value=str(self.environment.rows))
        tk.Entry(size_frame, textvariable=self.rows_var, width=5).grid(row=0, column=1)

        tk.Label(size_frame, text="Columns:").grid(row=1, column=0)
        self.cols_var = tk.StringVar(value=str(self.environment.cols))
        tk.Entry(size_frame, textvariable=self.cols_var, width=5).grid(row=1, column=1)

        # Obstacle density
        tk.Label(self.control_frame, text="\nObstacle Density (0-1):").pack(anchor=tk.W, pady=(10, 5))
        self.density_var = tk.StringVar(value=str(self.environment.obstacle_density))
        tk.Entry(self.control_frame, textvariable=self.density_var, width=5).pack(anchor=tk.W)

        # Buttons
        buttons_frame = tk.Frame(self.control_frame)
        buttons_frame.pack(pady=10)

        tk.Button(buttons_frame, text="Generate Random Map", command=self.generate_new_map).grid(row=0, column=0, padx=5, pady=5)
        tk.Button(buttons_frame, text="Clear Path", command=self.clear_path).grid(row=0, column=1, padx=5, pady=5)

        # Pathfinding options
        tk.Label(self.control_frame, text="\nPathfinding Algorithm:").pack(anchor=tk.W, pady=(10, 5))
        self.algorithm_var = tk.StringVar(value="astar")
        algorithms = [
            ("IDDFS", "iddfs"),
            ("BFS", "bfs"),
            ("A*", "astar"),
            ("Greedy BFS", "greedy")
        ]
        for text, val in algorithms:
            tk.Radiobutton(
                self.control_frame,
                text=text,
                variable=self.algorithm_var,
                value=val
            ).pack(anchor=tk.W)

        tk.Button(self.control_frame, text="Find Path", command=self.find_path).pack(pady=5)

        # Animation controls
        tk.Label(self.control_frame, text="\nAnimation Controls:").pack(anchor=tk.W, pady=(10, 5))
        
        anim_frame = tk.Frame(self.control_frame)
        anim_frame.pack(pady=5)
        
        tk.Button(anim_frame, text="Start", command=self.start_animation).grid(row=0, column=0, padx=5)
        tk.Button(anim_frame, text="Pause", command=self.toggle_pause_animation).grid(row=0, column=1, padx=5)
        tk.Button(anim_frame, text="Reset", command=self.reset_animation).grid(row=0, column=2, padx=5)
        
        # Animation speed
        speed_frame = tk.Frame(self.control_frame)
        speed_frame.pack(pady=5, anchor=tk.W)
        
        tk.Label(speed_frame, text="Speed:").grid(row=0, column=0, padx=5)
        self.speed_var = tk.DoubleVar(value=0.1)
        tk.Scale(
            speed_frame, 
            from_=0.01, to=0.5, 
            resolution=0.01, 
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            command=self.update_animation_speed
        ).grid(row=0, column=1, padx=5)

        # Status
        tk.Label(self.control_frame, text="\nStatus:").pack(anchor=tk.W, pady=(10, 5))
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(self.control_frame, textvariable=self.status_var, width=30, anchor=tk.W, wraplength=200).pack(anchor=tk.W)

        # Statistics
        tk.Label(self.control_frame, text="\nPath Statistics:").pack(anchor=tk.W, pady=(10, 5))
        self.stats_var = tk.StringVar(value="No path found yet")
        tk.Label(self.control_frame, textvariable=self.stats_var, width=30, anchor=tk.W, wraplength=200).pack(anchor=tk.W)

    def update_mode(self):
        """
        Update click mode based on user selection.
        """
        self.mode = self.mode_var.get()

    def generate_new_map(self):
        """
        Generate a new environment with user-specified size and obstacle density.
        """
        try:
            rows = int(self.rows_var.get())
            cols = int(self.cols_var.get())
            density = float(self.density_var.get())

            if rows < 5 or cols < 5:
                self.status_var.set("Grid size must be at least 5x5")
                return

            if density < 0 or density > 0.5:
                self.status_var.set("Density must be between 0 and 0.5")
                return

            if self.use_advanced_environment:
                self.environment = AdvancedDroneEnvironment(rows, cols, density)
            else:
                self.environment = DroneEnvironment(rows, cols, density)

            self.path_planner_basic = DronePathPlanner(self.environment)
            self.path_planner_extended = ExtendedDronePathPlanner(self.environment)
            if self.multi_drone_mode:
                self.multi_drone_planner = MultiDronePathPlanner(self.environment, num_drones=2)

            self.canvas_width = cols * self.cell_size
            self.canvas_height = rows * self.cell_size
            self.canvas.config(width=self.canvas_width, height=self.canvas_height)

            self.environment.generate_random_environment()
            if isinstance(self.environment, AdvancedDroneEnvironment):
                self.environment.generate_wind_field()

            self.draw_grid()
            self.status_var.set("New map generated")
            self.stats_var.set("No path found yet")
            
            # Cancel any running animation
            self.stop_animation()

        except ValueError:
            self.status_var.set("Invalid input values")

    def clear_path(self):
        """
        Clear any existing path data.
        """
        self.environment.path = []
        self.environment.visited_nodes = set()
        if self.multi_drone_mode and self.multi_drone_planner:
            for drone in self.multi_drone_planner.drones:
                drone['path'] = []
        self.draw_grid()
        self.status_var.set("Path cleared")
        self.stats_var.set("No path found yet")
        
        # Cancel any running animation
        self.stop_animation()

    def find_path(self):
        """
        Run the selected pathfinding algorithm to find a path.
        """
        algo = self.algorithm_var.get()

        if self.multi_drone_mode:
            self.multi_drone_planner.plan_paths(algorithm=algo)
            # Summarize
            paths = self.multi_drone_planner.get_paths()
            msg_lines = []
            total_nodes_explored = 0
            for i, path in enumerate(paths):
                if path:
                    msg_lines.append(f"Drone {i} path length: {len(path)}")
                else:
                    msg_lines.append(f"Drone {i} no path found")

            self.status_var.set("Multi-drone pathfinding complete")
            self.stats_var.set("\n".join(msg_lines))
        else:
            if not self.environment.start or not self.environment.goal:
                self.status_var.set("Please set start and goal")
                return
            self.status_var.set(f"Finding path with {algo}...")
            self.root.update()

            start_time = time.time()
            if algo == 'iddfs':
                path = self.path_planner_basic.iterative_deepening_dfs(
                    self.environment.start,
                    self.environment.goal
                )
                stats_planner = self.path_planner_basic
            elif algo == 'bfs':
                path = self.path_planner_extended.bfs(
                    self.environment.start,
                    self.environment.goal
                )
                stats_planner = self.path_planner_extended
            elif algo == 'astar':
                path = self.path_planner_extended.a_star_search(
                    self.environment.start,
                    self.environment.goal
                )
                stats_planner = self.path_planner_extended
            elif algo == 'greedy':
                path = self.path_planner_extended.greedy_best_first_search(
                    self.environment.start,
                    self.environment.goal
                )
                stats_planner = self.path_planner_extended
            else:
                path = None
                stats_planner = None

            execution_time = time.time() - start_time
            if path:
                self.status_var.set(f"Path found! Length: {len(path)}")
                self.stats_var.set(
                    f"Path length: {len(path)}\n"
                    f"Nodes explored: {len(self.environment.visited_nodes)}\n"
                    f"Max nodes in memory: {stats_planner.max_nodes_expanded if stats_planner else 0}\n"
                    f"Execution time: {execution_time:.3f} s"
                )
            else:
                self.status_var.set("No path found!")
                self.stats_var.set(
                    f"Nodes explored: {len(self.environment.visited_nodes)}\n"
                    f"Max nodes in memory: {stats_planner.max_nodes_expanded if stats_planner else 0}\n"
                    f"Execution time: {execution_time:.3f} s"
                )

        self.draw_grid()
        # Reset animation state in case we start animation after finding a new path
        self.reset_animation()

    def on_canvas_click(self, event):
        """
        Handle user clicks on the grid to place obstacles, set start/goal, etc.
        """
        col = event.x // self.cell_size
        row = event.y // self.cell_size
        if row < 0 or row >= self.environment.rows or col < 0 or col >= self.environment.cols:
            return

        if self.mode == "OBSTACLE":
            is_obstacle = self.environment.grid[row][col] == 1
            if isinstance(self.environment, AdvancedDroneEnvironment):
                # If it was a dynamic obstacle, remove it
                if (row, col) in self.environment.dynamic_obstacles and is_obstacle:
                    self.environment.dynamic_obstacles.remove((row, col))
                self.environment.set_obstacle(row, col, not is_obstacle)
            else:
                self.environment.set_obstacle(row, col, not is_obstacle)

            # If removing an obstacle from start/goal
            if self.environment.start == (row, col) and not is_obstacle:
                self.environment.start = None
            if self.environment.goal == (row, col) and not is_obstacle:
                self.environment.goal = None

        elif self.mode == "START":
            if self.environment.grid[row][col] == 0:
                self.environment.start = (row, col)
            else:
                self.status_var.set("Cannot place start on an obstacle")

        elif self.mode == "GOAL":
            if self.environment.grid[row][col] == 0:
                self.environment.goal = (row, col)
            else:
                self.status_var.set("Cannot place goal on an obstacle")

        elif self.mode == "DRONE0_START":
            if self.environment.grid[row][col] == 0:
                self.multi_drone_planner.set_drone_start(0, row, col)
            else:
                self.status_var.set("Cannot place drone 0 start on obstacle")

        elif self.mode == "DRONE0_GOAL":
            if self.environment.grid[row][col] == 0:
                self.multi_drone_planner.set_drone_goal(0, row, col)
            else:
                self.status_var.set("Cannot place drone 0 goal on obstacle")

        elif self.mode == "DRONE1_START":
            if self.environment.grid[row][col] == 0:
                self.multi_drone_planner.set_drone_start(1, row, col)
            else:
                self.status_var.set("Cannot place drone 1 start on obstacle")

        elif self.mode == "DRONE1_GOAL":
            if self.environment.grid[row][col] == 0:
                self.multi_drone_planner.set_drone_goal(1, row, col)
            else:
                self.status_var.set("Cannot place drone 1 goal on obstacle")

        self.environment.path = []
        self.environment.visited_nodes = set()
        if self.multi_drone_mode:
            for drone in self.multi_drone_planner.drones:
                drone['path'] = []

        self.stats_var.set("No path found yet")
        self.draw_grid()
        self.reset_animation()

    def draw_grid(self):
        """
        Draw the entire grid (obstacles, free cells, visited cells, path, start, goal).
        Also handle multi-drone path visualization if multi_drone_mode is True.
        """
        self.canvas.delete("all")

        # Draw cells
        for row in range(self.environment.rows):
            for col in range(self.environment.cols):
                x1 = col * self.cell_size
                y1 = row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size

                if isinstance(self.environment, AdvancedDroneEnvironment):
                    if self.environment.grid[row][col] == 1:
                        color = "black"  # static obstacle
                    elif (row, col) in self.environment.dynamic_obstacles:
                        color = "brown"  # dynamic obstacle
                    elif (row, col) in self.environment.visited_nodes:
                        color = "light blue"
                    else:
                        color = "white"
                else:
                    if self.environment.grid[row][col] == 1:
                        color = "black"
                    elif (row, col) in self.environment.visited_nodes:
                        color = "light blue"
                    else:
                        color = "white"

                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="gray")

        # If multi-drone
        if self.multi_drone_mode:
            # Draw each drone's path in a different color
            colors = ["green", "orange", "purple", "cyan"]
            for i, drone in enumerate(self.multi_drone_planner.drones):
                path = drone['path']
                if path:
                    path_color = colors[i % len(colors)]
                    for j in range(len(path) - 1):
                        r1, c1 = path[j]
                        r2, c2 = path[j + 1]
                        x1 = c1 * self.cell_size + self.cell_size // 2
                        y1 = r1 * self.cell_size + self.cell_size // 2
                        x2 = c2 * self.cell_size + self.cell_size // 2
                        y2 = r2 * self.cell_size + self.cell_size // 2
                        self.canvas.create_line(x1, y1, x2, y2, fill=path_color, width=2)
                        self.canvas.create_oval(x1 - 3, y1 - 3, x1 + 3, y1 + 3, fill=path_color, outline="")

                    # Last point
                    if path:
                        r, c = path[-1]
                        x = c * self.cell_size + self.cell_size // 2
                        y = r * self.cell_size + self.cell_size // 2
                        self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill=path_color, outline="")

            # Draw drone start/goal
            for i, drone in enumerate(self.multi_drone_planner.drones):
                if drone['start']:
                    r, c = drone['start']
                    x = c * self.cell_size + self.cell_size // 2
                    y = r * self.cell_size + self.cell_size // 2
                    self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="blue", outline="")
                    self.canvas.create_text(x, y, text=f"S{i}", fill="white", font=("Arial", 12, "bold"))
                if drone['goal']:
                    r, c = drone['goal']
                    x = c * self.cell_size + self.cell_size // 2
                    y = r * self.cell_size + self.cell_size // 2
                    self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="red", outline="")
                    self.canvas.create_text(x, y, text=f"G{i}", fill="white", font=("Arial", 12, "bold"))

        else:
            # Draw single path
            path = self.environment.path
            if path:
                for i in range(len(path) - 1):
                    r1, c1 = path[i]
                    r2, c2 = path[i + 1]
                    x1 = c1 * self.cell_size + self.cell_size // 2
                    y1 = r1 * self.cell_size + self.cell_size // 2
                    x2 = c2 * self.cell_size + self.cell_size // 2
                    y2 = r2 * self.cell_size + self.cell_size // 2
                    self.canvas.create_line(x1, y1, x2, y2, fill="green", width=2)
                    self.canvas.create_oval(x1 - 3, y1 - 3, x1 + 3, y1 + 3, fill="green", outline="")

                # Last point
                if path:
                    rr, cc = path[-1]
                    x = cc * self.cell_size + self.cell_size // 2
                    y = rr * self.cell_size + self.cell_size // 2
                    self.canvas.create_oval(x - 3, y - 3, x + 3, y + 3, fill="green", outline="")

            # Draw start and goal
            if self.environment.start:
                row, col = self.environment.start
                x = col * self.cell_size + self.cell_size // 2
                y = row * self.cell_size + self.cell_size // 2
                self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="blue", outline="")
                self.canvas.create_text(x, y, text="S", fill="white", font=("Arial", 12, "bold"))

            if self.environment.goal:
                row, col = self.environment.goal
                x = col * self.cell_size + self.cell_size // 2
                y = row * self.cell_size + self.cell_size // 2
                self.canvas.create_oval(x - 10, y - 10, x + 10, y + 10, fill="red", outline="")
                self.canvas.create_text(x, y, text="G", fill="white", font=("Arial", 12, "bold"))

    ############################################################################
    # 4.2. ANIMATION FUNCTIONS
    ############################################################################
    
    def update_animation_speed(self, value):
        """
        Update the animation speed based on slider value
        """
        self.animation_speed = float(value)
        
    def start_animation(self):
        """
        Start the drone animation along the path
        """
        if not self.environment.path:
            self.status_var.set("No path to animate!")
            return
            
        if self.animation_running:
            return
            
        self.animation_running = True
        self.animation_paused = False
        self.status_var.set("Animation running...")
        
        # If animation was reset, start from the beginning
        if self.animation_path_index == 0:
            self.draw_grid()  # Redraw grid to show the path
            
        self.animate_step()
    
    def stop_animation(self):
        """
        Stop the animation and clean up
        """
        if self.animation_timer:
            self.root.after_cancel(self.animation_timer)
            self.animation_timer = None
        self.animation_running = False
        self.animation_paused = False
        
    def reset_animation(self):
        """
        Reset the animation to the start
        """
        self.stop_animation()
        self.animation_path_index = 0
        self.draw_grid()
        self.status_var.set("Animation reset")
        
    def toggle_pause_animation(self):
        """
        Pause or resume the animation
        """
        if not self.animation_running:
            return
            
        self.animation_paused = not self.animation_paused
        
        if self.animation_paused:
            if self.animation_timer:
                self.root.after_cancel(self.animation_timer)
                self.animation_timer = None
            self.status_var.set("Animation paused")
        else:
            self.status_var.set("Animation resumed")
            self.animate_step()
            
    def animate_step(self):
        """
        Animate a single step of the drone movement
        """
        if not self.animation_running or self.animation_paused:
            return
            
        path = self.environment.path
        
        # Clear previous drone
        self.canvas.delete("drone")
        
        if self.animation_path_index < len(path):
            # Get current position
            row, col = path[self.animation_path_index]
            x = col * self.cell_size + self.cell_size // 2
            y = row * self.cell_size + self.cell_size // 2
            
            # Draw the drone at current position
            if self.drone_icon:
                drone_id = self.canvas.create_image(x, y, image=self.drone_icon, tags="drone")
            else:
                drone_shapes = self.create_drone_shape(x, y, size=self.cell_size//3, color="#3498db")
                for shape in drone_shapes:
                    self.canvas.itemconfig(shape, tags="drone")
            
            # Increment the path index for next step
            self.animation_path_index += 1
            
            # Schedule the next animation step
            delay_ms = int(self.animation_speed * 1000)
            self.animation_timer = self.root.after(delay_ms, self.animate_step)
        else:
            # End of path reached
            self.animation_running = False
            self.status_var.set("Animation complete")
            
            # Draw drone at the goal
            if self.environment.goal:
                row, col = self.environment.goal
                x = col * self.cell_size + self.cell_size // 2
                y = row * self.cell_size + self.cell_size // 2
                
                if self.drone_icon:
                    drone_id = self.canvas.create_image(x, y, image=self.drone_icon, tags="drone")
                else:
                    drone_shapes = self.create_drone_shape(x, y, size=self.cell_size//3, color="#2ecc71")  # Green at goal
                    for shape in drone_shapes:
                        self.canvas.itemconfig(shape, tags="drone")

    def start_dynamic_updates(self):
        """
        Start dynamic updates for advanced environment features (e.g., moving obstacles).
        Called automatically during initialization if environment is advanced.
        """
        if isinstance(self.environment, AdvancedDroneEnvironment):
            self.schedule_update()

    def schedule_update(self):
        """
        Schedule the next update of dynamic obstacles.
        """
        self.update_dynamic_obstacles()
        self.update_timer = self.root.after(1000, self.schedule_update)

    def update_dynamic_obstacles(self):
        """
        Update environment (move dynamic obstacles) and redraw.
        """
        if isinstance(self.environment, AdvancedDroneEnvironment):
            self.environment.update_environment()
            self.draw_grid()

################################################################################
# 5. MAIN FUNCTION
################################################################################

def main():
    """
    Entry point for running the simulator.
    """
    root = tk.Tk()
    # Pass multi_drone=True to demonstrate multi-drone
    app = DroneSimulatorGUI(root, rows=20, cols=20, multi_drone=False)
    root.mainloop()

if __name__ == "__main__":
    main()