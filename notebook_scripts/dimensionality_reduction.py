from sklearn.decomposition import PCA


def perform_PCA(X_train_scaled,
                X_val_scaled,
                X_test_scaled,
                n_components: int = 6):
    pca = PCA(n_components=n_components)
    X_train_pc = pca.fit_transform(X_train_scaled)
    X_test_pc = pca.transform(X_test_scaled)
    X_val_pc = pca.transform(X_val_scaled)
    print(f"X_train_pc: {X_train_pc.shape}, X_val_pc: {X_val_pc.shape}, X_test_pc: {X_test_pc.shape}")
    return X_train_pc, X_val_pc, X_test_pc