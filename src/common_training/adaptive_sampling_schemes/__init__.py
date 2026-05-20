#Intentionally empty. Importing from this package's submodules (e.g. help_functions)
#must not trigger loading of the schemes, because base_dataset.py reaches
#help_functions.jacobian_geometry while src.common_training.common_functions is still
#mid-initialization. The scheme dispatcher lives in `.dispatcher` and is imported
#explicitly by `src.common_training.adaptive_sampling`.
