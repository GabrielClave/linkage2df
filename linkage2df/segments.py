import pandas as pd
import numpy as np
from scipy.cluster import hierarchy

def merge_horizontal_segments(df:pd.DataFrame, default_cluster:str = "0") -> pd.DataFrame:
    """
    Merge horizontal segments in a DataFrame of dendrogram segments.

    Args:
        df (pd.DataFrame): DataFrame containing segments with columns:
            - x_start: start x-coordinate of the segment
            - x_end: end x-coordinate of the segment
            - y_start: start y-coordinate of the segment
            - y_end: end y-coordinate of the segment
            - type: type of the segment (horizontal or vertical)
            - merge_id: identifier for the merging in the linkage matrix
            - clusters: cluster ID for the segment
        
        default_cluster (str): Default cluster ID to assign when merging segments with different clusters.

    Returns:
        df (pd.DataFrame): DataFrame with merged horizontal segments.
        The merged segments will have the same structure as the input DataFrame,
        but with overlapping horizontal segments combined into single segments.
    """
    # Separate horizontal and vertical segments
    horizontal = df[df["type"] == "horizontal"].copy()
    vertical = df[df["type"] != "horizontal"].copy()  # Keep other segments as they are

    merged_segments = []

    for y, group in horizontal.groupby("y_start"):
        # Sort by start coordinate
        group = group.sort_values("x_start").reset_index(drop=True)

        # Start with the first segment
        cur_start = group.loc[0, "x_start"]
        cur_end = group.loc[0, "x_end"]
        current_cluster = group.loc[0,"clusters"]
        current_merge_id = group.loc[0, "merge_id"]

        for i in range(1, len(group)):
            row = group.loc[i]

            if row["x_start"] <= cur_end: # Overlapping: extend the current merged segment

                cur_end = max(cur_end, row["x_end"])

                # we take the maximum merge_id, as it is the last one in the linkage matrix
                # however we break the bottom-up structure of the dendrogram
                current_merge_id = max(current_merge_id, row["merge_id"])
                # Check if the cluster is the same
                if row["clusters"] != current_cluster:
                    # Different cluster, mark as default
                    current_cluster = default_cluster

            else:
                # No overlap: save current, start a new one
                merged_segments.append({"x_start": cur_start, "y_start": y, "x_end": cur_end, "y_end": y, "merge_id": current_merge_id , "clusters": current_cluster , "type": "horizontal"})
                cur_start = row["x_start"]
                cur_end = row["x_end"]
                current_cluster = row["clusters"]

        # save the last segment
        merged_segments.append({"x_start": cur_start, "y_start": y, "x_end": cur_end, "y_end": y, "merge_id": current_merge_id , "clusters": current_cluster , "type": "horizontal"})

    # Convert merged segments to DataFrame
    merged_df = pd.DataFrame(merged_segments)

    # Combine with vertical segments
    result = pd.concat([vertical, merged_df], ignore_index=True)

    return result

def propagate_clusters(linkage: np.ndarray, clusters: np.ndarray, default_cluster = "0") -> dict[int, str]:
    """
    Propagate clusters upward through the dendrogram segments DataFrame.  
    This function iteratively assigns clusters to parent segments based on their children's clusters.  
    If all children belong to the same cluster, the parent is assigned that cluster.  
    If children belong to different clusters, the parent is assigned a neutral cluster.

    Args:
        linkage (np.ndarray): linkage matrix, typically from scipy.cluster.hierarchy.linkage
        clusters (np.ndarray): array of clusters for the leaves, typically output from scipy.cluster.hierarchy.fcluster
        default_cluster (str): Default cluster ID to assign when merging segments with different clusters.

    Returns:
        cluster_mapping (dict[int, str]): a mapping from "merge index" to clusterID
    """

    # first n observations are the leaves, and are assigned to their cluster
    cluster_mapping = { i: str(cluster) for i, cluster in enumerate(clusters) }

    n_leaves = len(clusters)  # number of leaves is one more than the number of links

    for i in range(linkage.shape[0]):
        if cluster_mapping[linkage[i,0]] == cluster_mapping[linkage[i,1]]:
            # both children are in the same cluster, the parent inherits the same cluster
            cluster_mapping[i + n_leaves] = cluster_mapping[linkage[i,0]]
        else:
            # children are in different clusters, the parent is assigned to the default cluster
            cluster_mapping[i + n_leaves] = default_cluster
    
    return cluster_mapping

def linkage_to_segments(linkage: np.ndarray, clusters: np.ndarray | None = None, default_cluster: str = "0" , labels: np.ndarray | None = None) -> pd.DataFrame:
    """
    Generate a DataFrame of dendrogram segments to use with plotnine, with cluster-based coloring.

    This function processes a linkage object and cluster labels, assigns clusters
    to parent segments based on children clusters, and propagates cluster membership
    upward through the hierarchy.

    Args:
        linkage (np.ndarray): linkage matrix, typically from scipy.cluster.hierarchy.linkage
        clusters (np.ndarray): array of clusters for the leaves, typically output from scipy.cluster.hierarchy.fcluster
        default_cluster (str): Default cluster ID.
        labels (np.ndarray): labels for the leaves, used for plotting leaf names in the dendrogram.  
        The order should match the order of leaves in the linkage matrix, and so the order of the rows in the original array

    Returns:
        df_segments: pd.DataFrame
        A DataFrame where each row represents a segment in the dendrogram,  
        with the following columns:  
        - x_start, x_end, y_start, y_end: Coordinates of the segment's endpoints.
        - is_leaf: Whether the segment corresponds to a leaf.
        - rank: Rank of the leaf based on its position in the dendrogram.
        - cluster: Cluster assigned to the segment.
        - type: Whether the segment is 'vertical' or 'horizontal'.
    """

    dendrogram = hierarchy.dendrogram(linkage, no_plot=True, labels=labels, link_color_func=lambda x: str(x))
    # dendrogram['color_list'] = id of the merge (row in the linkage matrix)
    segments = []
    for x, y, cid_str in zip(dendrogram['icoord'], dendrogram['dcoord'], dendrogram['color_list'] ):
        merge_id = int(cid_str)
        for i in range(3):  # 3 lines per cluster connection
            xmin, xmax = sorted(x[i:i+2])
            ymin, ymax = sorted(y[i:i+2])
            segments.append({'x_start': xmin, 'x_end': xmax, 'y_start': ymin, 'y_end': ymax, "merge_id": merge_id})
    
    df_segments = pd.DataFrame(segments)

    if clusters is None: # if no clusters are provided, assign default cluster
        n_obs = linkage.shape[0] + 1
        cluster_mapping = {i: default_cluster for i in range(len(range(2 * n_obs - 1)))}
    else:
        cluster_mapping = propagate_clusters(linkage, clusters, default_cluster)

    df_segments['clusters'] = df_segments['merge_id'].map(cluster_mapping)

    # remove "points"
    points_ind = df_segments[(df_segments["x_start"]==df_segments["x_end"]) & (df_segments["y_start"]==df_segments["y_end"])].index
    df_segments = df_segments.drop(points_ind)

    # Add type (horizontal/vertical)
    df_segments["type"] = "horizontal"
    df_segments["type"] = df_segments["type"].mask(df_segments["x_start"] == df_segments["x_end"], "vertical")

    # merge horizontal segments
    df_segments = merge_horizontal_segments(df_segments, default_cluster)

    # Identify leaf segments and assign rank
    df_segments["is_leaf"] = df_segments["y_start"] == 0
    leaf_indices_sorted = df_segments[df_segments["is_leaf"]].sort_values("x_start").index # indices of leaf segment, left to right in the dendrogram

    df_segments.loc[leaf_indices_sorted, "rank"] = np.arange(len(leaf_indices_sorted))
    df_segments["label"] = pd.Series([pd.NA] * len(df_segments), dtype="string")
    df_segments.loc[leaf_indices_sorted, "label"] =dendrogram["ivl"] # labels for the leaves

    return df_segments
