# CoBe-Human-Analysis

This directory contains the analysis code and Jupyter notebooks used for the CoBe project. It documents the processing, classification and analysis of fountain behaviour, including manual and automatic annotations, supervised and unsupervised classification approaches, and the investigation of predator behavioural patterns across experimental conditions.

## 0. Requirements and execution

The notebooks rely on the project-specific Python modules in `notebook_scripts` and the associated HDF5 database files.

The notebooks should be executed in the project environment with the required Python dependencies installed. Some workflows also depend on external video and data directories, which may need to be configured according to the local environment.

## 1. Fountain Analysis: `fountain_classification.ipynb`

### 1.1 Integration of manual annotations into the HDF5 database

Manual annotations were integrated into the existing HDF5 database (`bout_info_with_glued_bouts-aut_fnt1.h5`). The `Excluded` annotations from `bout_info.xlsx` were transferred to the corresponding bouts and stored under `bout_characteristics/excluded`.

### 1.2 Calculation of the manual fountain score

A manual fountain score was calculated for each bout by summing three manually annotated behavioural components:

- Swarm splitting (`manual_splitting_score`)
- Arch formation (`manual_arches_score`)
- Swarm reunition (`manual_reunition_score`)

The resulting score was stored in the HDF5 database under `evasion_qualities/manual_fountain_score`.

### 1.3 Evaluation of automatic fountain detection against manual annotations

Automatic fountain detection was evaluated against manual annotations at the individual evasion level. Automatic fountain classification was based on the combination of the automatically detected fountain trend and a combined fountain quality threshold of 0.6.

Only bouts that were not manually excluded and had matching numbers of automatically and manually detected evasions were included in the comparison. Experiments `6095799011` and `2868834012` were excluded.

#### 1.3.1 Automatic and manual fountain classification

Evasions were classified into four categories according to agreement between automatic and manual fountain detection:

- True positives (TP): Fountain detected by both methods.
- True negatives (TN): Non-fountain detected by both methods.
- False positives (FP): Fountain detected automatically but not manually.
- False negatives (FN): Fountain detected manually but not automatically.

The total number of classifications, classification counts and overall mismatch proportion were calculated.

#### 1.3.2 Analysis of classification disagreements

False-positive and false-negative classifications were investigated to identify differences in the underlying fountain metrics.

Distributions of the following metrics were compared between false positives and false negatives:

- Combined fountain quality (`fnt_combined_quality`)
- Maximum circularity (`fnt_max_circ`)
- Minimum polarisation (`fnt_min_pol`)

Additionally, automatic and manual assessments of swarm splitting, arch formation and fountain classification were compared for false-positive and false-negative cases.

#### 1.3.3 Comparison of correctly classified evasions

True-positive and true-negative classifications were examined to assess the distribution of combined fountain quality values. This provided an additional comparison of the automatic metrics between correctly identified fountains and non-fountains.

#### 1.3.4 Comparison of automatic and manual component detection

Automatic and manual detection of individual fountain components were compared, focusing on:

- Swarm splitting
- Arch formation
- Overall fountain classification

The occurrence of each component was quantified separately for false-positive and false-negative classifications.

#### 1.3.5 Relationship between circularity and polarisation

Maximum circularity and inverse minimum polarisation (`1 - fnt_min_pol`) were plotted against each other to investigate their relationship with fountain classification.

The distributions were visualised according to true-positive, true-negative, false-positive and false-negative classifications. Additional scatter plots compared the separation between manually and automatically classified fountains.

#### 1.3.6 SVM classification based on circularity and polarisation

Support Vector Machine (SVM) classifiers were trained using maximum circularity and inverse minimum polarisation as input features.

Three kernel types were evaluated:

- Linear
- Polynomial
- Radial basis function (RBF)

Classification accuracy and confusion matrices were calculated for each kernel. Decision boundaries and support vectors were visualised to examine the separation between fountain and non-fountain evasions.

### 1.4 Analysis of manually excluded bouts

The number and proportion of manually excluded bouts were calculated for each experimental round.

The analysis included:

- Total number of bouts.
- Number of excluded bouts.
- Percentage of excluded bouts relative to the total number of bouts.

The results were visualised using stem plots to compare the number and proportion of excluded bouts across experimental rounds.

### 1.5 Fountain Detection Across Experimental Rounds

Automatic and manual fountain detection were compared across experimental rounds. Fountain counts and success frequencies were calculated at the individual level, with separate analyses for individual and shared rounds.

The analysis considered both the exclusion of manually excluded bouts and their treatment as non-fountains.

#### 1.5.1 Automatic Fountain Detection

Automatic fountain detection was based on the combination of the automatically detected fountain trend (`fnt_according_to_trends`) and a combined fountain quality threshold of 0.6.

For each individual and experimental round, the following metrics were extracted:

- Number of detected fountains.
- Number of analysed bouts.
- Fountain success frequency (number of fountains divided by number of bouts).
- Combined fountain quality.
- Minimum polarisation.
- Maximum circularity.
- Cumulative number of fountains across bout order.
- Cumulative number of fountains over experimental time.

Individual-level metrics were visualised using stem plots, histograms and boxplots. Cumulative fountain counts were plotted both against bout order and against the actual timestamps of evasions.

Two exclusion strategies were considered:

- **Without manually excluded bouts:** Manually excluded bouts were omitted from the analysis.
- **Including manually excluded bouts as non-fountains:** Manually excluded bouts were retained, with all their evasions treated as non-fountains.

##### Individual experimental rounds

The individual experimental rounds were analysed separately:

- P1 and P2.
- P1, P2 and P1R1.
- P1R1.
- P1R2.
- P1R3.

For P1R3, results from P1R1 and P1R2 were included as previous experimental rounds to facilitate comparisons across successive rounds.

##### Shared rounds (SH)

Shared rounds were analysed separately for the two participants within each experiment.

Fountain counts, success frequencies and fountain quality metrics were calculated independently for each participant. Visualisations distinguished the two participants using separate colour schemes.

The same two exclusion strategies were applied as for individual experimental rounds.

#### 1.5.2 Manual Fountain Detection

The individual-level analysis was repeated using manually annotated fountain classifications instead of automatic fountain detection.

Manual fountain detection was based on `manual_fountain_detected` in the HDF5 database. The same metrics and visualisation strategies were used to enable comparisons between automatic and manual classification.

##### Individual experimental rounds

Manual fountain counts and success frequencies were calculated for P1, P2, P1R1, P1R2 and P1R3.

The analysis was performed both with and without manually excluded bouts, following the same exclusion strategies used for automatic detection.

##### Shared rounds (SH)

Manual fountain detection was evaluated separately for both participants in shared rounds.

Fountain counts, success frequencies and cumulative fountain counts were calculated independently for each participant. Results were visualised using the same approach as for automatic fountain detection.

### 1.6 Unsupervised classification of fountain behaviour

Unsupervised classification was explored as an alternative approach to identifying fountain behaviour. The workflow combined temporal feature extraction using Continuous Wavelet Transform (CWT), dimensionality reduction using UMAP and K-means clustering.

The resulting clusters were evaluated against manual fountain annotations to assess classification performance and characterise the behavioural patterns identified by the unsupervised approach.

#### 1.6.1 Exploration of alternative classification strategies

Alternative approaches to fountain classification were explored to identify a suitable unsupervised workflow for distinguishing fountain and non-fountain behaviour.

#### 1.6.2 Dataset construction and temporal feature extraction

A dataset was constructed from behavioural time series surrounding detected evasions. Temporal windows were extracted relative to evasion events, using 30 seconds before and 30 seconds after each evasion.

Experiments `6095799011`, `2868834012`, `9699700731` and `3125015070` were excluded from the workflow.

#### 1.6.3 Continuous Wavelet Transform

Continuous Wavelet Transform (CWT) was used to extract temporal features from the behavioural time series.

Two wavelet types were considered:

- Mexican hat (`mexh`)
- First-order Gaussian (`gaus1`)

The resulting wavelet representations were used as input for subsequent dimensionality reduction and clustering.

#### 1.6.4 Data partitioning

The dataset was partitioned into training and validation subsets to allow evaluation of the clustering-based classification workflow.

#### 1.6.5 Dimensionality reduction using UMAP

Uniform Manifold Approximation and Projection (UMAP) was used to reduce the dimensionality of the extracted CWT features and obtain a lower-dimensional representation of the behavioural data.

#### 1.6.6 K-means clustering

K-means clustering was applied to the UMAP representation to identify groups of evasions with similar behavioural patterns.

#### 1.6.7 Validation and classification performance

Clustering results were evaluated against manual fountain annotations. Cluster labels were assigned to fountain and non-fountain categories using a predefined label mapping.

Classification accuracy was assessed for both training and validation datasets.

#### 1.6.8 Characterisation of behavioural clusters

The identified clusters were examined to investigate their behavioural characteristics and their relationship with manually annotated fountain behaviour.

#### 1.6.9 Characterisation of classification outcomes

Classification outcomes were examined to understand the correspondence between unsupervised cluster assignments and manual fountain annotations.

#### 1.6.10 Individual-level fountain classification metrics

Unsupervised classification results were linked to individual evasion identifiers to enable subsequent comparisons of fountain classification at the individual level.

#### 1.6.11 Comparison of fountain classification methods

Unsupervised classification results were compared with the existing automatic fountain detection method and manual fountain annotations.

The comparison considered fountain classification outcomes and individual-level fountain counts.

##### Comparison of success rates across experimental conditions

Individual-level fountain success rates were compared across experimental conditions using the different classification approaches.

##### Comparison of fountain counts across classification methods

The number of detected fountains was compared between classification methods to assess differences in the resulting fountain counts.

### 1.7 Unsupervised classification based on predator behaviour

A further unsupervised classification approach was developed using predator behavioural features. The aim was to investigate whether patterns in predator behaviour could provide additional information for distinguishing fountain and non-fountain evasions.

#### 1.7.1 Final workflow and feature extraction

The final classification workflow and the associated predator behavioural features were established for subsequent clustering analysis.

#### 1.7.2 Exploration of predator behavioural patterns

Predator behavioural patterns were explored to identify features that could distinguish different types of evasions.

##### Initial approach angles across bout positions

Initial predator approach angles were examined across different positions within bouts to investigate potential changes in predator behaviour over the course of an experimental bout.

#### 1.7.3 Final clustering results

The final clustering results were examined to characterise the behavioural groups identified using predator-related features.

## 2. Additional classification workflows: `fountain_classification.ipynb`

The `fountain_classification.ipynb` notebook explores alternative fountain classification strategies based on Continuous Wavelet Transform (CWT), Principal Component Analysis (PCA) and machine learning classifiers.

Two classification approaches were investigated:

- Support Vector Machine (SVM), using manually annotated fountain classifications as reference labels.
- K-means clustering, using unsupervised clustering followed by evaluation against manual annotations.

The workflows were implemented in `notebook_scripts.workflows.cwt_pca`.

### 2.1 Exploration of alternative classification strategies

Several variations of the CWT–PCA–SVM workflow were evaluated to investigate the influence of different behavioural features, temporal windows and dimensionality reduction settings on fountain classification.

The following configurations were explored:

- **Basic workflow:** CWT feature extraction followed by PCA and SVM classification.
- **Inclusion of predator metrics:** Predator behavioural features were added to the classification dataset. Seven PCA components were retained.
- **Asymmetric temporal window:** The analysis window was defined relative to the beginning of the bout, using 10 seconds before and 20 seconds after the reference point.
- **Predator metrics with asymmetric temporal window:** Predator features were combined with the asymmetric temporal window configuration. Seven PCA components were retained.
- **Addition of minimum and maximum metrics:** Minimum and maximum values of behavioural features were included alongside the original features. Five PCA components were retained.
- **Distance to centre of mass (CoM):** Classification was restricted to distance-to-CoM features. Five PCA components were retained.
- **Minimum and maximum metrics with distance to CoM:** Minimum and maximum metrics were combined with distance-to-CoM features.
- **Circularity only:** Classification was restricted to circularity-related features. Three PCA components were retained.
- **Circularity and distance to CoM:** Circularity and distance-to-CoM features were combined. Four PCA components were retained.

Linear and radial basis function (RBF) kernels were used for the SVM classifiers.

An additional configuration used a symmetric temporal window of 20 seconds before and after the reference point, retaining eight PCA components.

### 2.2 K-means classification using PCA

In addition to supervised SVM classification, K-means clustering was investigated using the CWT–PCA workflow.

Two configurations were evaluated using a temporal window of 30 seconds before and after the reference point, with eight PCA components:

- **Clustering using the first two principal components:** K-means clustering was performed using only the first two PCA components.
- **Clustering using all retained principal components:** K-means clustering was performed using the complete PCA representation.

Both configurations included validation datasets.

### 2.3 Validation and classification performance

K-means cluster assignments were compared against manual fountain annotations using `get_accuracy_kmeans`.

Cluster labels were mapped to fountain and non-fountain categories using the predefined mapping `[1, 0]`.

Classification performance was evaluated separately for:

- Training dataset.
- Validation dataset.

This allowed the comparison of clustering performance across the two PCA configurations and an assessment of how well the resulting clusters corresponded to manually annotated fountain behaviour.

## 3. Unsupervised classification of fountain behaviour:`fountain_unsupervised.ipynb`

### 3.1 Exploration of alternative classification strategies

Exploration of unsupervised classification approaches using Continuous Wavelet Transform (CWT) features and UMAP dimensionality reduction. Different feature configurations are evaluated to investigate their influence on the separation of behavioural patterns.

The following configurations are explored:
- Addition of minimum and maximum signal metrics.
- Classification using distance to the centre of mass (CoM).
- Combination of minimum/maximum metrics and distance to CoM.
- Classification using circularity alone.
- Combination of circularity and distance to CoM.
- Variation of temporal window sizes and number of clusters.

### 3.2 Dataset construction and temporal feature extraction

Construction of the dataset for unsupervised classification using behavioural time-series data. Circularity and polarisation signals are extracted and organised into temporal feature representations for subsequent dimensionality reduction and clustering.

### 3.3 Continuous Wavelet Transform

Application of the Continuous Wavelet Transform to extract time-frequency representations of behavioural signals.

Comparison of different wavelet functions, including Mexican Hat ('mexh') and Gaussian ('gaus1'), to investigate their suitability for representing temporal behavioural patterns.

### 3.4 Data partitioning

Preparation of training and validation datasets for unsupervised classification.

Selected individuals are excluded from the analysis to investigate the effect of dataset composition on clustering results. Different temporal windows are also evaluated, including symmetric windows around the behavioural event.

### 3.5 Dimensionality reduction using UMAP

Application of Uniform Manifold Approximation and Projection (UMAP) to reduce the dimensionality of the extracted CWT features.

Exploration of different UMAP configurations, including the number of neighbours, to investigate the resulting representation of behavioural patterns.

### 3.6 K-means clustering

Application of K-means clustering to the reduced feature representations to identify groups of similar behavioural patterns.

Different numbers of clusters are explored, and cluster assignments are compared with the available manual labels to identify the correspondence between unsupervised clusters and fountain behaviour.

### 3.7 Validation and classification performance

Evaluation of clustering performance using training and validation datasets.

Cluster assignments are mapped to binary fountain classifications based on their correspondence with the manual labels. Classification accuracy is subsequently evaluated for both datasets.

### 3.8 Characterisation of behavioural clusters

Characterisation of the identified clusters through visualisation of the original behavioural signals.

Circularity and polarisation time series are plotted for individual samples within each cluster, together with the corresponding mean signal. This allows the temporal characteristics and behavioural patterns associated with each cluster to be examined.

### 3.9 Characterisation of classification outcomes

Comparison of unsupervised classifications with manual labels to identify:
- True negatives.
- False positives.
- False negatives.
- True positives.

Circularity and polarisation signals are visualised for each classification outcome to investigate the behavioural characteristics associated with correct and incorrect classifications.

### 3.10 Individual-level fountain classification metrics

Extraction and visualisation of classification metrics at the individual level using the final cluster-derived labels.

Individual-level metrics are plotted to investigate variation in classification outcomes across individuals.

### 3.11 Comparison of fountain classification methods

Exploration of the final UMAP representation through interactive visualisation of behavioural samples.

The interactive UMAP visualisation integrates manual labels and unsupervised classification results with the corresponding behavioural videos, enabling inspection of individual samples and comparison of the identified clusters with observed behaviour.

## 4. Unsupervised classification based on predator behaviour: `fountain_unsupervised_predator_metrics.ipynb`

### 4.1 Final workflow and feature extraction
- Application of the UMAP and K-means clustering workflow to predator behavioural metrics.
- Extraction of predator attack angle, distance to centre of mass, speed and straightness.
- Comparison of Continuous Wavelet Transform configurations (Mexican hat, Gaussian and Morlet wavelets).
- Evaluation of different feature combinations, including acceleration and straightness, with and without CWT.
- Comparison of clustering results with and without shared experimental rounds (SH).
- Validation using training and validation datasets.

### 4.2 Exploration of predator behavioural patterns

#### Initial approach angles across bout positions
- Comparison of predator behavioural metrics between manually classified fountain and non-fountain evasions.
- Analysis of predator attack straightness across behavioural groups.
- Investigation of attack angles at different time points before evasion onset.
- Grouping of evasions according to initial predator approach angles and comparison of their behavioural patterns.
- Comparison of initial approach angles between manually classified fountain and non-fountain evasions.
- Analysis of the distribution of initial approach angles across individual bouts.
- Examination of bout position and participant representation across experimental rounds.
- Comparison of participant numbers reaching successive bout positions, both overall and separately by experimental round.

### 4.3 Final clustering results
- Comparison of predator behavioural metrics across the resulting K-means clusters.
- Characterisation of cluster-specific predator movement patterns using attack straightness and other predator metrics.
- Comparison of clustering configurations and their resulting behavioural groupings.
- Visualisation of predator-based clusters alongside labels obtained from the fountain classification workflow.
- Inspection of dataset construction and filtering, including missing bouts, excluded annotations, invalid temporal windows and missing predator metrics.
- Diagnostic comparison of expected and actual evasion counts to assess data consistency.


