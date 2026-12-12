# Team Time Paradox  
Link to [contest page on kaggle](https://www.kaggle.com/c/landmark-retrieval-challenge#evaluation)

# Google Landmark Retrieval

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


Image retrieval is a fundamental problem in computer vision: given a query image, can you find similar images in a large database? This is especially important for query images containing landmarks, which accounts for a large portion of what people like to photograph.

We try to find similar images from a database of images given a query image

## How it works

1. **Embed** - a pretrained CNN (ResNet-50 by default, in PyTorch) runs over every image with its
   final classification layer removed, leaving one 2048-number embedding per image.
2. **Reduce** - embeddings are L2-normalised and compressed with PCA.
3. **Cluster** - k-means groups the index images; each query is assigned to a cluster.
4. **Retrieve** - nearest neighbours over the whole index gives a ranked list for each query.

Nothing is trained on labels: steps 2-4 are unsupervised and fitted on the index images only.

| File | Purpose |
| --- | --- |
| `src/features.py` | images -> CNN embeddings |
| `src/unsupervised.py` | PCA, k-means, nearest neighbours |
| `src/__main__.py` | command line, runs the steps in order |

## Getting Started

Needs Python 3.10+. A CUDA GPU is used if there is one.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running

Put the index and query images in two folders. File names (without extension) are used as image ids.

```
python src path/to/index path/to/query --test-csv test.csv
```

Results go to `output/`:

- `submission.csv` - `id,images`, the Kaggle format, best match first
- `clusters.csv` - the cluster of every index and query image
- `index_embeddings.npz`, `query_embeddings.npz` - raw embeddings; pass `--reuse` to skip recomputing them
  (only when the image folders have not changed)

Useful options (`python src --help` lists all):

- `--backbone resnet101` - any torchvision classification CNN, e.g. `efficientnet_v2_s`, `convnext_tiny`, `vgg16`
- `--clusters 15000` - fix the number of clusters. By default powers of two up to 1024 are tried and the
  best silhouette score wins, so set this yourself for the full Kaggle dataset
- `--top-k 100` - images returned per query

## Results

As of the date this is written (April 27th) we are ranked 59 of 132 teams in the competition.

S.No| Configuration | Result
--- | --- | --- 
1  | VGG16 and Kmeans (original 2018 TensorFlow version) | 0.004



## Authors

* **Nihal Soans** - [nihalsoans91](https://github.com/nihalsoans91)
* **Vamsi Nadella** - [vamsi3309](https://github.com/vamsi3309)
* **Vinay Kumar** - [vinayawsm](https://github.com/vinayawsm)


See also the list of [contributors](https://github.com/dsp-uga/time-paradox/blob/master/CONTRIBUTORS.md) who participated in this project.

## License

This project is licensed under the MIT License - see the [LICENSE.md](LICENSE.md) file for details

## Acknowledgments and References

* Hat tip to anyone who's code was used
* Udacity 



