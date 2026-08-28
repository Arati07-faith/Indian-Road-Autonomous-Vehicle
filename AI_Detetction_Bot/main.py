import subprocess
import sys

print("\n================================")
print("SIH AUTONOMOUS VEHICLE SYSTEM")
print("================================\n")

print("STEP 1: Running perception...")
subprocess.run([sys.executable, "src/perception.py"])

print("\nSTEP 2: Running path planner...")
subprocess.run([sys.executable, "src/path_planner.py"])

print("\nSTEP 3: Creating visual result...")
subprocess.run([sys.executable, "src/visual_planner.py"])

print("\n================================")
print("COMPLETE!")
print("================================")
print("Check the outputs folder.")