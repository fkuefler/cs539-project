
"""P3: Inspect tumor distribution in the dataset."""

from collections import Counter

from p3.dataset import BrainTumorDataset


def inspect_dataset(split="train", max_cases=1):
    dataset = BrainTumorDataset(
        split_name=split,
        max_cases=max_cases,
    )

    tumor_slices = 0
    empty_slices = 0
    tumor_pixels = 0
    slice_areas = []

    for i in range(len(dataset)):
        _, mask = dataset[i]

        pixels = int(mask.sum().item())
        tumor_pixels += pixels

        if pixels > 0:
            tumor_slices += 1
            slice_areas.append(pixels)
        else:
            empty_slices += 1

    print("\nDataset Inspection")
    print("=" * 40)
    print("Split:", split)
    print("Total slices:", len(dataset))
    print("Tumor slices:", tumor_slices)
    print("Empty slices:", empty_slices)
    print("Total tumor pixels:", tumor_pixels)

    if slice_areas:
        print("Average tumor pixels per positive slice:",
              sum(slice_areas) / len(slice_areas))
        print("Largest tumor slice:", max(slice_areas))
        print("Smallest tumor slice:", min(slice_areas))


if __name__ == "__main__":
    inspect_dataset()
