A repository for plotting longitude, latitude, density data from an xlsx file.

To set up the python environment:
```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

To run the script on a particular xlsx data file use, e.g.:
```
ython3 plot_density.py <xlsx data file> --projection north --craters
```
for a northern projection with crater outlines drawn.