## Running "Jupyter" in VSCode
Do not create Jupyter notebooks; the `.py` files can be run interactively as if they were Jupyter notebooks if you use VSCode. The file is like below:
```python
#%%
import numpy as np  # this code is in cell 1
#%%
x = np.array([1, 2, 3])  # this code is in cell 2
#%%
x  # this code is in cell 3
```
VSCode will detect the `#%%` symbols as new Jupyter cells. The UI will allow you to click a "Run Cell" option, which will open up an interactive terminal displaying the output of running just one cell.


## Updating requirements
If you find that a package you need was not installed by `pip install -r requirements.txt`, add it to the file. Then, add and commit `requirements.txt`.
