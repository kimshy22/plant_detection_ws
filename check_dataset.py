import os

for root, dirs, files in os.walk("Dataset"):
    print(root, "->", len([f for f in files if f.endswith('.JPG')]))
