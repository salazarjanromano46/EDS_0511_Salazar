
import os
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import SpectralClustering, Birch
from sklearn.mixture import GaussianMixture
from scipy.stats import skew, zscore

class WaterQualityAnalyticsPipeline:

    def __init__(self, dataset_path):

        self.dataset_path = dataset_path
        self.raw_df = None
        self.cleaned_df = None
        self.filtered_df = None
        self.cluster_df = None

        os.makedirs("outputs", exist_ok=True)
        os.makedirs("data", exist_ok=True)

    def ingest_dataset(self):

        try:
            self.raw_df = pd.read_csv(self.dataset_path)

            print("\\n================================================")
            print("DATASET INGESTION SUCCESSFUL")
            print("================================================")

            print(self.raw_df.head())

        except FileNotFoundError:
            print("Dataset file not found.")

        except Exception as e:
            print(f"Ingestion Error: {e}")

    def clean_dataset(self):

        try:

            self.cleaned_df = self.raw_df.copy()

            initial_rows = len(self.cleaned_df)

            self.cleaned_df.drop_duplicates(inplace=True)

            duplicate_removed = initial_rows - len(self.cleaned_df)

            print("\\nDuplicate Records Removed:", duplicate_removed)

            for col in self.cleaned_df.columns:

                self.cleaned_df[col] = pd.to_numeric(
                    self.cleaned_df[col],
                    errors='coerce'
                )

            print("\\nMissing Values Before Cleaning:")
            print(self.cleaned_df.isnull().sum())

            self.cleaned_df.fillna(
                self.cleaned_df.median(numeric_only=True),
                inplace=True
            )

            print("\\nMissing Values After Cleaning:")
            print(self.cleaned_df.isnull().sum())

            self.cleaned_df["tds_ph_ratio"] = (
                self.cleaned_df["Solids"] /
                (self.cleaned_df["ph"] + 1e-5)
            )

            self.cleaned_df["buffer_index"] = (
                self.cleaned_df["Hardness"] /
                (self.cleaned_df["ph"] + 1e-5)
            )

            self.cleaned_df["water_stability_index"] = (
                self.cleaned_df["Conductivity"] *
                self.cleaned_df["ph"]
            )

            self.cleaned_df["turbidity_deviation"] = (
                self.cleaned_df["Turbidity"] -
                self.cleaned_df["Turbidity"].mean()
            )

            self.filtered_df = self.cleaned_df[
                (
                    self.cleaned_df["ph"] >
                    self.cleaned_df["ph"].median()
                )
                &
                (
                    self.cleaned_df["Solids"] >
                    self.cleaned_df["Solids"].mean()
                )
            ].copy()

            print("\\n================================================")
            print("FILTERED DATASET CREATED")
            print("================================================")
            print(self.filtered_df.head())

            numeric_df = self.filtered_df.select_dtypes(include=[np.number])

            z_scores = np.abs(zscore(numeric_df))

            self.filtered_df = self.filtered_df[
                (z_scores < 3).all(axis=1)
            ]

            self.filtered_df.to_csv(
                "data/dataset_cleaned.csv",
                index=False
            )

            print("\\nDataset cleaning completed successfully.")

        except Exception as e:
            print(f"Cleaning Error: {e}")

    def statistical_analysis(self):

        try:

            print("\\n================================================")
            print("DESCRIPTIVE STATISTICS")
            print("================================================")

            descriptive_stats = self.filtered_df.describe()

            print(descriptive_stats)

            print("\\n================================================")
            print("VARIANCE")
            print("================================================")

            variance_values = np.var(
                self.filtered_df.select_dtypes(include=[np.number]),
                axis=0
            )

            print(variance_values)

            print("\\n================================================")
            print("SKEWNESS")
            print("================================================")

            skewness_values = skew(
                self.filtered_df.select_dtypes(include=[np.number]),
                axis=0
            )

            print(skewness_values)

            print("\\n================================================")
            print("CORRELATION MATRIX")
            print("================================================")

            correlation_matrix = self.filtered_df.corr(
                numeric_only=True
            )

            print(correlation_matrix)

            correlation_matrix.to_csv(
                "outputs/correlation_matrix.csv"
            )

        except Exception as e:
            print(f"Statistical Analysis Error: {e}")

    def clustering_analysis(self):

        try:

            feature_columns = [
                "ph",
                "Hardness",
                "Solids",
                "Chloramines",
                "Sulfate",
                "Conductivity",
                "Turbidity",
                "tds_ph_ratio",
                "buffer_index",
                "water_stability_index"
            ]

            feature_matrix = self.filtered_df[
                feature_columns
            ]

            scaler = StandardScaler()

            scaled_features = scaler.fit_transform(
                feature_matrix
            )

            spectral_model = SpectralClustering(
                n_clusters=3,
                affinity='nearest_neighbors',
                assign_labels='kmeans',
                random_state=42
            )

            self.filtered_df["SpectralCluster"] = (
                spectral_model.fit_predict(scaled_features)
            )

            birch_model = Birch(
                threshold=0.5,
                branching_factor=50,
                n_clusters=3
            )

            self.filtered_df["BirchCluster"] = (
                birch_model.fit_predict(scaled_features)
            )

            gaussian_model = GaussianMixture(
                n_components=3,
                covariance_type='full',
                random_state=42
            )

            self.filtered_df["GaussianCluster"] = (
                gaussian_model.fit_predict(scaled_features)
            )

            self.cluster_df = self.filtered_df.copy()

            self.cluster_df.to_csv(
                "outputs/clustered_dataset.csv",
                index=False
            )

            print("\\n================================================")
            print("CLUSTERING COMPLETED")
            print("================================================")

            print(
                self.cluster_df[
                    [
                        "SpectralCluster",
                        "BirchCluster",
                        "GaussianCluster"
                    ]
                ].head()
            )

        except Exception as e:
            print(f"Clustering Error: {e}")

    def generate_static_visualizations(self):

        try:

            correlation_data = self.cluster_df.corr(
                numeric_only=True
            )

            plt.figure(figsize=(12, 8))

            plt.imshow(correlation_data)

            plt.colorbar()

            plt.xticks(
                range(len(correlation_data.columns)),
                correlation_data.columns,
                rotation=90
            )

            plt.yticks(
                range(len(correlation_data.columns)),
                correlation_data.columns
            )

            plt.title(
                "Correlation Heatmap"
            )

            plt.tight_layout()

            plt.savefig(
                "outputs/correlation_heatmap.png"
            )

            plt.close()

            plt.figure(figsize=(10, 6))

            plt.hist(
                self.cluster_df["Solids"],
                bins=30
            )

            plt.xlabel("Total Dissolved Solids")

            plt.ylabel("Frequency")

            plt.title(
                "Total Dissolved Solids Distribution"
            )

            plt.savefig(
                "outputs/tds_distribution.png"
            )

            plt.close()

            plt.figure(figsize=(8, 6))

            plt.boxplot(
                self.cluster_df["ph"]
            )

            plt.title(
                "pH Distribution Boxplot"
            )

            plt.savefig(
                "outputs/ph_boxplot.png"
            )

            plt.close()

            plt.figure(figsize=(10, 6))

            scatter = plt.scatter(
                self.cluster_df["ph"],
                self.cluster_df["Solids"],
                c=self.cluster_df["SpectralCluster"]
            )

            plt.xlabel("pH")

            plt.ylabel("Total Dissolved Solids")

            plt.title(
                "Spectral Clustering Visualization"
            )

            plt.colorbar(scatter)

            plt.savefig(
                "outputs/spectral_clustering.png"
            )

            plt.close()

            print("\\nStatic visualizations generated.")

        except Exception as e:
            print(f"Visualization Error: {e}")

    def generate_animated_visualizations(self):

        try:

            figure_one, axis_one = plt.subplots(
                figsize=(10, 6)
            )

            x_values = np.arange(
                len(self.cluster_df[:100])
            )

            y_values = self.cluster_df[
                "Solids"
            ].values[:100]

            def update_line(frame):

                axis_one.clear()

                axis_one.plot(
                    x_values[:frame],
                    y_values[:frame]
                )

                axis_one.set_title(
                    "Animated TDS Trend"
                )

                axis_one.set_xlabel(
                    "Observation Index"
                )

                axis_one.set_ylabel(
                    "Total Dissolved Solids"
                )

            animation_line = FuncAnimation(
                figure_one,
                update_line,
                frames=100,
                interval=100
            )

            animation_line.save(
                "outputs/animated_trend.gif",
                writer="pillow"
            )

            plt.close()

            figure_two, axis_two = plt.subplots(
                figsize=(10, 6)
            )

            def update_histogram(frame):

                axis_two.clear()

                axis_two.hist(
                    self.cluster_df["Solids"].sample(
                        min(250, len(self.cluster_df))
                    ),
                    bins=20
                )

                axis_two.set_title(
                    "Animated TDS Distribution"
                )

                axis_two.set_xlabel(
                    "Total Dissolved Solids"
                )

                axis_two.set_ylabel(
                    "Frequency"
                )

            animation_histogram = FuncAnimation(
                figure_two,
                update_histogram,
                frames=50,
                interval=150
            )

            animation_histogram.save(
                "outputs/animated_distribution.gif",
                writer="pillow"
            )

            plt.close()

            print("\\nAnimated visualizations generated.")

        except Exception as e:
            print(f"Animation Error: {e}")

    def run_pipeline(self):

        self.ingest_dataset()

        self.clean_dataset()

        self.statistical_analysis()

        self.clustering_analysis()

        self.generate_static_visualizations()

        self.generate_animated_visualizations()

        print("\\n================================================")
        print("ENVIRONMENTAL ANALYTICS PIPELINE COMPLETED")
        print("================================================")

if __name__ == "__main__":

    analytics_pipeline = WaterQualityAnalyticsPipeline(
        "data/dataset_original.csv"
    )

    analytics_pipeline.run_pipeline()
