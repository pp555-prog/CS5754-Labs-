# Colab workflow

1. Upload the zip to Google Drive, for example:
   - `MyDrive/ECE5755/cuda_exercise.zip`

2. Upload the notebook to Colab:
   - `cuda_exercise_colab.ipynb`

3. In the first notebook cell set the project path to wherever you saved the zip or extracted project folder, when you run the notebook Colab will prompt you to mount Google Drive:

- If your file is in `MyDrive/ECE5755`, then use that folder as `BASE_DIR`.
- If you have only the zip, the notebook will unzip it automatically.
- If you already have the extracted `cuda_exercise` folder, the notebook will use that directly.

4. After that, the notebook should work normally through the assignment, including the first five parts.

Important:
- You need the project folder or zip, not just the notebook.
- The zip should contain the top-level `cuda_exercise/` folder.
- The notebook must run from the project root, or imports and `make` will fail.

5. Editing files
- Once the notebook has run and the `cuda_exercise` folder has been unpacked, you can edit or reupload the project files directly in the extracted folder on google drive, including the CUDA kernels in `src/`.
