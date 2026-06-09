import os
root = 'Dataset'
classes = sorted(os.listdir(root))
total = 0
for c in classes:
    n = len(os.listdir(os.path.join(root, c)))
    total += n
    print(f"{c}: {n}")
print(f"\nTotal: {total} images across {len(classes)} classes")
# Check a sample image
sample = os.listdir(os.path.join(root, classes[0]))[0]
print(f"\nSample file: {sample}")
