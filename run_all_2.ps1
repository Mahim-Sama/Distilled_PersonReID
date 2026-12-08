python kaggle/setup_code_dataset.py --create
kaggle datasets status mahfuzurmahimrahman/reid-code     
python kaggle/kgl.py push --method tangent --unfreeze 12 --iters 30 --name kaggle_smoke_u12 --extra "--P 8"
python kaggle/kgl.py status                             
python kaggle/kgl.py fetch
