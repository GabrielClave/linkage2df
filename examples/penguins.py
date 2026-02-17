import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
import seaborn as sns

from linkage2df.segments import linkage_to_segments

########################################
######## linkage and clustering ########
########################################

# Load penguins dataset
penguins = sns.load_dataset("penguins")

# Drop rows with missing values
penguins = penguins.dropna()
# Sample 30 penguins proportionally by species
np.random.seed(42)
sampled = penguins.groupby("species").apply(lambda x: x.sample(frac= 30 / len(penguins)))
sampled.reset_index(inplace=True)

# Choose numeric features for clustering
features = sampled[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)

# Compute linkage matrix & clusters
linkage_matrix = linkage(X_scaled, method="ward")
clusters = fcluster(linkage_matrix, t=6, criterion='distance')

# Convert linkage matrix to segments DataFrame
df = linkage_to_segments(linkage_matrix, clusters=clusters)

########################################
#### generating the dendrogram plot ####
########################################

# applying log scale to y-coordinates
df["y_start_log"] = df["y_start"].apply(lambda x: np.log10(x+1))
df["y_end_log"] = df["y_end"].apply(lambda x: np.log10(x+1))

# creating a dataframe for x-axis labels + additional variables
full_data_df = df[df["is_leaf"]].copy()
full_data_df.index = pd.Index(full_data_df["label"].astype(int))
full_data_df = pd.concat([full_data_df, sampled], axis = 1)
full_data_df['species_letter'] = full_data_df["species"].apply(lambda x: x[0])
full_data_df["wrong_species"] = (full_data_df["species"] == "Chinstrap") & (full_data_df["clusters"] == "3")

# create a dataframe to add custom text
df_texts = pd.DataFrame({
    'x_start': [-7]*3,
    'x_end': [-7]*3,
    'y_start_log': [-0.05, -0.1, -0.15],
    'y_end_log': [-0.05, -0.1, -0.15],
    'texts': ["Species", "Sex", "Mass"]
})

from plotnine import (
    ggplot, aes, geom_segment, geom_point, geom_text,
    scale_color_manual, scale_size, theme_minimal, theme,
    element_blank, element_text, guides, guide_legend,
    coord_cartesian, ggsave
)

p = (
    ggplot(df) +
    geom_segment(aes(x='x_start', y='y_start', xend='x_end', yend='y_end'), size = 0.75)
) + theme_minimal()

# Main plot
p = (
    ggplot(df, aes(color = 'clusters')) +
    geom_segment(aes(x='x_start', y='y_start_log', xend='x_end', yend='y_end_log'), size = 0.75) + 

    # Manual color mapping
    scale_color_manual(
        values={
            '0': "#cccccc",
            '1': "#416888",
            '2': "#A84419",
            '3': "#8F1161",
            'Female': "#C8A74D",
            'Male': "#0E6730",
        }
    ) +

    # Extra metadata layers (below the main axis)
    geom_text(
        data=full_data_df[~full_data_df["wrong_species"]],
        mapping=aes(x='x_start', y=-0.05, label='species_letter'),
        size=10,
        color="#141827"
    ) +
        geom_text(
        data=full_data_df[full_data_df["wrong_species"]],
        mapping=aes(x='x_start', y=-0.05, label='species_letter'),
        size=10,
        fontweight="bold",
        color="#981903"
    ) +
    geom_point(
        data=full_data_df,
        mapping=aes(x='x_start', y=-0.1, color='sex'),
        shape='s',
        alpha=0.8,
        size=4,
        show_legend=True
    ) +
    geom_point(
        data=full_data_df,
        mapping=aes(x='x_start', y=-0.15, size='body_mass_g'),
        alpha=0.5,
        show_legend=False  # Hides the size legend
    ) +

    # text overlay for the additional variables
    geom_text(
        data=df_texts,
        mapping=aes(x='x_start', y='y_start_log', label='texts'),
        size=10,
        color="#141827",
        ha='right',
    ) +

    # Adjust theme
    theme_minimal() +
    theme(
        axis_text_x=element_blank(),
        axis_title_y=element_blank(),
        axis_title_x=element_text(text="Penguins !"),
        panel_grid_major_x=element_blank(),  # Removes vertical lines
        panel_grid_minor_x=element_blank()
    ) +

    coord_cartesian(xlim=(-30, df["x_start"].max())) +

    # Tidy up the guides
    guides(
        size=False,  # remove body_mass_g size
        color=guide_legend(override_aes={
            "linetype": ["solid", "solid", "solid", "solid", "None", "None"],
            "shape":    ['', '', '', '', "s", "s"]
        }) 
)
)
p