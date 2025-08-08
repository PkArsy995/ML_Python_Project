# ML_Python_Project
Comparing Meat Spoilage and Bacterial Content Via K-Nearest Neighbours and Random Forest
This Python project is a rework of an older project programmed in R. 
The purpose of this project is to analyze food quality of meat in the United Kingdom using machine learning algorithms: 
K-Nearest Neighbours (KNN) and Random Forest (RF) and exploratory data analysis techniques. 
There are four datasets that will be examined. 
The first dataset contains bacterial counts, Pseudomonas (a common bacteria in meat spoilage) 
and the total viable count (TVC), enose (the measure of spoilage via electronic nose technology), 
High performance liquid chromatography (HPLC), which provides microbial metabolic products as a numerical estimate (used as biomarkers for spoilage), 
and finally the sensory score determines by the taste panel (1=fresh, 2=semi-fresh, 3=spoiled).

Workflow:
1) Exploratory Data Analysis: PCA plot, Boxplots, Scatterplot
2) Machine Learning Classification: Confusion Matrix, Miclassified Samples barplot, Cumulative Mean accuracy
3) Machine Learning Regression: Scatterplot using RMSE of observed and Predicted Values

Output:

Exploratory Data Analysis
<img width="468" height="266" alt="image" src="https://github.com/user-attachments/assets/9ba0415c-b2ad-4aa1-99ab-b35d3b2253b8" />
<img width="468" height="266" alt="image" src="https://github.com/user-attachments/assets/d8cb1de0-8e8f-4658-962a-9b9210089a97" />
<img width="486" height="278" alt="image" src="https://github.com/user-attachments/assets/e59eb442-99c0-4e68-9506-11a6a5b18e42" />
<img width="409" height="294" alt="image" src="https://github.com/user-attachments/assets/68f87469-1b2e-4848-89b2-68f9a871d3c5" />
<img width="466" height="290" alt="image" src="https://github.com/user-attachments/assets/ee8e7291-1243-43a6-8252-b8c696319836" />

Machine Learning Classification (Sample from first Dataset)
<img width="404" height="221" alt="image" src="https://github.com/user-attachments/assets/4db80227-5dae-42d6-bc25-4e01cfb23599" />
<img width="279" height="228" alt="image" src="https://github.com/user-attachments/assets/31faed01-56a2-4e94-8c78-a20828a78e2f" />
<img width="289" height="228" alt="image" src="https://github.com/user-attachments/assets/72884f87-6255-414f-9394-c3f05aa66ad7" />

Machine Learning Regression (Sample from first Dataset)
<img width="279" height="228" alt="image" src="https://github.com/user-attachments/assets/d658bd39-7fea-46f4-b7e1-a289721b355d" />
<img width="279" height="228" alt="image" src="https://github.com/user-attachments/assets/dd6c30c6-50ab-4c81-a1b1-d496f1f6bc3e" />
<img width="283" height="228" alt="image" src="https://github.com/user-attachments/assets/d68dd7de-0fd6-4d60-8b1b-7aa1ceb33e97" />
<img width="279" height="228" alt="image" src="https://github.com/user-attachments/assets/55eafe65-3dfa-47d5-ab8a-8484633f5add" />

Libraries Used:
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.transforms as transforms
import pandas as pd
import seaborn as sns
import plotly.express as px
import statistics
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, ConfusionMatrixDisplay
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.metrics import accuracy_score
from pypalettes import get_hex
from matplotlib.lines import Line2D
















