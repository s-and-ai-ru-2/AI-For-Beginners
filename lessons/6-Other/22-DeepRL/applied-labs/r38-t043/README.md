# Finite-state reward trace

The reinforcement learning lesson introduces environments, rewards, and episodes. This deterministic simulation traces a short episode driven by a fixed action sequence. It provides no learning algorithm or trained policy.

Start at state `0`. Each action moves one position within states `0` through `2`. Only entry into state `2` earns a reward of `1`. The episode stops on entry into state `2`, at five steps, or when actions run out. Two right moves end at state `2` with total reward `1`. Six left moves hit the five-step cap at state `0` with total reward `0`. The tests compare the complete trace against an independent table of expected transitions.

Run from the repository root with Python 3. The example and tests use only the standard library.

```bash
python3 lessons/6-Other/22-DeepRL/applied-labs/r38-t043/example.py
```

Expected output

```json
{"steps":[{"from":0,"action":"right","to":1,"reward":0},{"from":1,"action":"right","to":2,"reward":1}],"final_state":2,"total_reward":1,"stop":"terminal"}
```

Run the checks from the repository root.

```bash
python3 -m unittest discover -s lessons/6-Other/22-DeepRL/applied-labs/r38-t043 -p "test_*.py"
```
