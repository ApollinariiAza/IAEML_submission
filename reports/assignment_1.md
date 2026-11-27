# Assignment 1 — Robotaxi Environment

Apollinariia Azarskova

## Vehicle dynamics
The environment extends the supplied `BaseEnv` with heading and forward speed. A kinematic bicycle model provides continuous acceleration and steering rather than instantaneous changes in direction. Actions are clipped to [-1, 1] and scaled by 2 and 0.65 radians, respectively. Wheelbase is 0.8 and maximum speed is 3 in simulation units. The simulation runs at 60 Hz. Resistance is modeled as 0.2v + 0.05v². At each step, speed is updated and clipped to [0, 3], heading is advanced by dt × v × tan(steering)/0.8, and position is advanced using the updated speed and heading. This is a simplified forward-only model, not a full tire-force model.

## Observations and reward
The 70-dimensional observation contains normalized distance to the path (1), local path direction (2), 32 two-component collision rays (64), normalized speed (1), and relative goal position (2). Directions and goal coordinates are expressed in the vehicle frame. The baseline reward is 2 times the reduction in Euclidean goal distance, minus 0.002 per step and 0.001 times squared normalized steering, plus 20 for success or minus 20 for collision. Episodes terminate on success, collision or the time limit. This dense progress term provides feedback before reaching the goal; its limitations are investigated in Assignment 2.

## Validation and technical difficulties
Integer convolutions in the supplied navigation implementation failed on the Colab GPU backend; their inputs were converted to float32. Scalar observation components also caused concatenation errors, resolved by flattening components. Tests covered acceleration, braking, resistance, steering, finite observations, batched execution and episode termination. The supplied collision convention uses a center-distance threshold of 1 rather than the sum of two displayed unit radii. This limits physical fidelity.

## Results and reproduction
The scripted demonstration is [environment.mp4](../videos/environment.mp4). It is not a learned controller. Run `notebooks/IAEML_Validation_Video.ipynb` in Colab with a GPU to reproduce validation and rendering. The environment implementation is in `src/env/robotaxi.py`.

## Personal reflection
I did not have much experience with this topic before, but it was interesting to try something new. The most challenging part for me was understanding JAX, since I was not familiar with this library and found some of its concepts difficult to understand. This assignment gave me a better idea of how vehicle movement and interactions with the environment can be simulated. If I had more time, I would like to improve the visual appearance of the environment. The current visualization looks a bit unusual, and I think a more realistic and intuitive design would make the simulation easier to understand and more enjoyable to use. I would also like to spend more time understanding JAX and the implementation of vehicle dynamics.
