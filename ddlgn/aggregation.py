def classify_aggregate(z, k_classes, tau, beta=0.0):
    #z: [batch_size, n_output_neurons]
    batch_size, n = z.shape
    assert n % k_classes == 0, "output width must divide evenly into k_classes"
    group_size = n // k_classes

    z_grouped = z.view(batch_size, k_classes, group_size)  # [batch, k, group_size]
    scores = z_grouped.sum(dim=-1) / tau + beta            # [batch, k]
    return scores  # we can feed this into cross-entropy; argmax(scores, dim=-1) = predicted class