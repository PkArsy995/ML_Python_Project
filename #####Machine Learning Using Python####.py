####Peter Arsanious Friday 18 July 2025###
#####Machine Learning Using Python####
###import Modules###
####Peter Arsanious Friday 18 July 2025###
#####Machine Learning Using Python####
###import Modules###
'''This project is to compare two different machine learning algorithms, KNN and Random Forest, in how they handle a two different datasets that relate to 
bacterial content in meat and whether or not they are spoiled using classification and regression algorithms. This project was originally done using R,
but this is coded in Python 3.13'''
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
###Import files####
Enose_file= open("/Users/peterarsanious/Documents/Bioinformatics_Notes/Machine Learning/Practical/Enose_data-1.csv",'r')
HPLC_file=open("/Users/peterarsanious/Documents/Bioinformatics_Notes/Machine Learning/Practical/HPLC_data-1 (1).csv",'r')
Sensory_file=open("/Users/peterarsanious/Documents/Bioinformatics_Notes/Machine Learning/Practical/Sensory_score-1 (1).csv",'r')
Bacterial_counts_file=open("/Users/peterarsanious/Documents/Bioinformatics_Notes/Machine Learning/Practical/Bacterial_Counts-1.csv",'r')

####Join files based on sample names using Pandas###
df_enose = pd.read_csv(Enose_file)
#print(df_enose)
df_sensory=pd.read_csv(Sensory_file)
#print(df_sensory)
df_HPLC=pd.read_csv(HPLC_file)
#print(df_HPLC)
df_Bacteria=pd.read_csv(Bacterial_counts_file)
#print(df_Bacteria)
merge_enose_HPLC=pd.merge(df_enose,df_HPLC, on='Sample')
#print(merge_enose_HPLC)
merge_enose_sensory=pd.merge(df_enose,df_sensory, on='Sample')
print(merge_enose_sensory)
merge_enose_sensory.set_index('Sample',inplace=True)
print(merge_enose_sensory)
merge_enose_HPLC.set_index('Sample',inplace=True)
#print(merge_enose_HPLC)
merge_sensory_HPLC=pd.merge(df_HPLC,df_sensory, on='Sample')
print(merge_sensory_HPLC)

#####Exploratory Data Analysis#####
###PCA Plots###
###PCA for Enose Data###
df_enose=pd.DataFrame(df_enose)
df_enose.set_index('Sample', inplace=True)
print(df_enose)
X=StandardScaler()
X_scaled=X.fit_transform(df_enose)
pca=PCA(n_components=2)
components=pca.fit_transform(df_enose)
fig=px.scatter_matrix(components)
X_pca=pca.fit_transform(X_scaled)
pca_results=pd.DataFrame(X_pca, columns= ['PCA1','PCA2'],
                         index=df_enose.index)
fig=px.scatter(pca_results, x='PCA1', y='PCA2', text=pca_results.index,
               title='PCA Plot for the Enose Dataframe')
fig.show()
####PCA for HPLC Data###
df_enose=pd.DataFrame(df_enose)
df_enose.set_index('Sample', inplace=True)
print(df_enose)
X=StandardScaler()
X_scaled=X.fit_transform(df_enose)
pca=PCA(n_components=2)
components=pca.fit_transform(df_enose)
fig=px.scatter_matrix(components)
X_pca=pca.fit_transform(X_scaled)
pca_results=pd.DataFrame(X_pca, columns= ['PCA1','PCA2'],
                         index=df_enose.index)
fig=px.scatter(pca_results, x='PCA1', y='PCA2', text=pca_results.index,
               title='PCA Plot for the Enose Dataframe')
fig.show()


###Extract temperature and time from sample column####
###Extract Temperature####
####Merge Data frame####
Bac_sensdf=pd.merge(df_Bacteria, df_sensory, on='Sample')
print(Bac_sensdf)
####Create and populate Temperature column###
Bac_sensdf['Temperature']= np.nan
Bac_sensdf['Temperature']=Bac_sensdf['Sample'].str.extract(r'(\d+)')
Bac_sensdf['Sample'] = Bac_sensdf['Sample'].astype(str)
Bac_sensdf['Sample'].iloc[0:2].str.startswith("F")
Bac_sensdf.loc[Bac_sensdf['Sample'].str.startswith('F'),'Temperature']=25
print(Bac_sensdf)
###Create and populate Time Column####
Bac_sensdf['Time']= np.nan
Bac_sensdf['Sample'] = Bac_sensdf['Sample'].astype(str)
Bac_sensdf['Time']=Bac_sensdf['Sample'].str.extract(r'(\d+)$')
Bac_sensdf['Time'] = Bac_sensdf['Time'].astype('Int64')
Bac_sensdf['Sample'].iloc[0:2].str.startswith("F")
Bac_sensdf.loc[Bac_sensdf['Sample'].str.startswith('F'),'Time']=0
print(Bac_sensdf)

####Create Boxplots using seaborn###
###boxplot for TVC###
sns.set_theme(style='darkgrid')
palette = get_hex("Acadia", keep_first_n=3)
sns.boxplot(data=Bac_sensdf, x='sensory', y='TVC', palette=palette)
plt.title("Boxplot of TVC vs. Sensory Score")
plt.figure()
plt.show()
####Boxplot for Pseudomonas###
sns.set_theme(style='darkgrid')
palettePseu = get_hex("Acadia", keep_first_n=3)
sns.boxplot(data=Bac_sensdf, x='sensory', y='Pseudomonads',palette=palettePseu)
plt.title("Boxplot of Pseudomonas vs. Sensory Score")
plt.figure()
plt.show()

#####Create Plots for Bacterial Counts and Time and Temperature using Matplotlib####
Bac_sensdf_melted=pd.melt(Bac_sensdf, id_vars= ["Time","Temperature"], value_vars= ["TVC", "Pseudomonads"], 
         var_name= "Bacteria_Type", value_name= "Bacterial_Counts")
print(Bac_sensdf_melted)
BacteriaTVC=Bac_sensdf_melted.loc[Bac_sensdf_melted['Bacteria_Type']=='TVC']
BacteriaPseu=Bac_sensdf_melted.loc[Bac_sensdf_melted['Bacteria_Type']=='Pseudomonads']
print(BacteriaTVC)
print(BacteriaPseu) 


plt.scatter(BacteriaPseu["Time"],BacteriaPseu["Bacterial_Counts"], 
             c=BacteriaPseu["Temperature"],marker='o', label='Pseudomonas')
plt.colorbar()
plt.title("Pseudomonas and TVC vs Time for each Temperature")
plt.scatter(BacteriaTVC["Time"],BacteriaTVC["Bacterial_Counts"],
              c=BacteriaTVC["Temperature"],marker='v', label='TVC')
legend=plt.legend()

legend_elements = [ ####Used ChatGpt for this part###
    Line2D([0], [0], marker='o', color='w', label='Pseudomonas',
           markerfacecolor='black', markersize=10),
    Line2D([0], [0], marker='v', color='w', label='TVC',
           markerfacecolor='black', markersize=10)
]

plt.legend(handles=legend_elements)
plt.figure()
plt.show()

####Classification Machine Learning#####
####Enose Classification using KNN Algorithm####
enose_sense=pd.DataFrame(merge_enose_sensory)
print(enose_sense)

X_enosesenseknn = enose_sense.drop('sensory', axis=1)
y_enosesenseknn = enose_sense['sensory']


#Split the enose sense dataset into training and test sets
X_trainESknn, X_testESknn, y_trainESknn, y_testESknn = train_test_split(X_enosesenseknn, y_enosesenseknn, 
                                                            test_size=0.3, random_state=100)

#Scale the features using StandardScaler
scaler = StandardScaler()
X_trainESknn = scaler.fit_transform(X_trainESknn)
X_testESknn = scaler.transform(X_testESknn)
knnES = KNeighborsClassifier(n_neighbors=3, weights='distance', algorithm='auto', leaf_size=150, p=2)
knnES.fit(X_trainESknn, y_trainESknn)
y_predESknn=knnES.predict(X_testESknn)
ConfusionMatrixDisplay(confusion_matrix(y_testESknn,y_predESknn)).plot()
plt.grid(False)
plt.show()
accuracy_ESknn = accuracy_score(y_testESknn, y_predESknn)
print("AccuracyESKnn:", accuracy_ESknn)

####100 iterations KNN### 
accuracy_100knn=[]
misclassified_resultsknnES=[]
for i in range (100):
    enose_sense=pd.DataFrame(merge_enose_sensory)
    X_enosesenseknn = enose_sense.drop('sensory', axis=1)
    y_enosesenseknn = enose_sense['sensory']
    X_trainESknn, X_testESknn, y_trainESknn, y_testESknn = train_test_split(X_enosesenseknn, y_enosesenseknn, 
                                                            test_size=0.3, random_state=i)
    X_trainESknn = scaler.fit_transform(X_trainESknn)
    X_testESknn = scaler.transform(X_testESknn)
    knn = KNeighborsClassifier(n_neighbors=3, weights='distance', algorithm='auto', leaf_size=150, p=1)
    knn.fit(X_trainESknn, y_trainESknn)
    y_predESknn=knn.predict(X_testESknn)
    accuracy = accuracy_score(y_testESknn,y_predESknn)
    accuracy_100knn.append(accuracy)
    misclassified_idxknnES = np.where(y_testESknn != y_predESknn)[0]
    if len(misclassified_idxknnES) > 0:
        for idx in misclassified_idxknnES:
            misclassified_resultsknnES.append({
                'iteration': i,
                'test_index': y_testESknn.index[idx],  # Original index in the dataset
                'true_label': y_testESknn.iloc[idx],
                'predicted_label': y_predESknn[idx],
                'features': X_testESknn[idx].tolist()  # Scaled features
            })
    misclassified_df = pd.DataFrame(misclassified_resultsknnES)
print("Accuracy over 100 runs:")
print(f"Mean Accuracy: {np.mean(accuracy_100knn):.4f}")
print(f"Std Accuracy: {np.std(accuracy_100knn):.4f}")
print(f"Min Accuracy: {np.min(accuracy_100knn):.4f}")
print(f"Max Accuracy: {np.max(accuracy_100knn):.4f}")
print("\nNumber of misclassified samples across all runs:", len(misclassified_df))
print("\nMisclassified Samples (first 5 rows):")
print(misclassified_df.head())
print("Accuracyknn100:", accuracy_100knn)
###Misclassified Samples Plot####
misclassified_dfknnES = pd.DataFrame(misclassified_resultsknnES)
mis_barplot=misclassified_dfknnES.groupby('iteration').size()
plt.title('Number of Misclassified Samples Per Iteration for ES KNN')
plt.xlabel('Iterations')
plt.ylabel('Value')
plt.bar(mis_barplot.index, mis_barplot.values)
plt.figure()
plt.show()
###Cumulative mean accuracy for Enose KNN Classification###
cum_mean_knn=[]
for i in range(len(accuracy_100knn)):
    mean=statistics.mean(accuracy_100knn[0:i+1])
    cum_mean_knn.append(mean)
print("cumulative is:",cum_mean_knn)
total=len(cum_mean_knn)
####Plot accuracy vs cumulative mean####
plt.figure()
plt.plot(cum_mean_knn)
plt.xlabel('Iteration')
plt.ylabel('Cumulative Accuracy')
plt.title('Cumulative Mean Accuracy over KNN 100 Iterations')
plt.show()

#### Random Forest Classification for Enose###
enose_sense=pd.DataFrame(merge_enose_sensory)
X_enosesenseRF = enose_sense.drop('sensory', axis=1)
y_enosesenseRF = enose_sense['sensory']
X_trainESrf, X_testESrf, y_trainESrf, y_testrf = train_test_split(X_enosesenseRF, y_enosesenseRF, 
                                                                  test_size=0.3, random_state=120)
rf=RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_split= 3, min_samples_leaf=3)
rf.fit(X_trainESrf,y_trainESrf)
y_predrf=rf.predict(X_testESrf)
ConfusionMatrixDisplay(confusion_matrix(y_testrf,y_predrf)).plot()
plt.grid(False)
plt.show()
accuracyrf=accuracy_score(y_testrf,y_predrf)
print("Accuracyrf:", accuracyrf)
###100 Iterations Random Forest CLassification##
accuracy_100ESrf=[]
misclassified_resultsEnoserf=[]
for i in range (100):
    enose_sense=pd.DataFrame(merge_enose_sensory)
    X_enosesenserf = enose_sense.drop('sensory', axis=1)
    y_enosesenserf = enose_sense['sensory']
    X_trainESrf, X_testESrf, y_trainESrf, y_testESrf = train_test_split(X_enosesenserf, y_enosesenserf, 
                                                            test_size=0.3, random_state=i)
    X_trainESrf = scaler.fit_transform(X_trainESrf)
    X_testESrf = scaler.transform(X_testESrf)
    rf= RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_split= 3, min_samples_leaf=3)
    rf.fit(X_trainESrf, y_trainESrf)
    y_predESrf=rf.predict(X_testESrf)
    accuracy = accuracy_score(y_testESrf, y_predESrf)
    accuracy_100ESrf.append(accuracy)
    misclassified_idxEnoserf = np.where(y_testESrf != y_predESrf)[0]
    if len(misclassified_idxEnoserf) > 0:
        for idx in misclassified_idxEnoserf:
            misclassified_resultsEnoserf.append({
                'iteration': i,
                'test_index': y_testESrf.index[idx],  # Original index in the dataset
                'true_label': y_testESrf.iloc[idx],
                'predicted_label': y_predESrf[idx],
                'features': X_testESrf[idx].tolist()  # Scaled features
            })
    misclassified_dfESrf = pd.DataFrame(misclassified_resultsEnoserf)
print("Accuracy over 100 runs:")
print(f"Mean Accuracy: {np.mean(accuracy_100ESrf):.4f}")
print(f"Std Accuracy: {np.std(accuracy_100ESrf):.4f}")
print(f"Min Accuracy: {np.min(accuracy_100ESrf):.4f}")
print(f"Max Accuracy: {np.max(accuracy_100ESrf):.4f}")
print("\nNumber of misclassified samples across all runs:", len(misclassified_dfESrf))
print("\nMisclassified Samples (first 5 rows):")
print(misclassified_dfESrf.head())    
print("Accuracyrf100:", accuracy_100ESrf)
#####Plot bar plot for misclassifieds###
misclassified_dfESrf = pd.DataFrame(misclassified_resultsEnoserf)
mis_barplotx=misclassified_dfESrf.groupby('iteration').size()
plt.title('Number of Misclassified Samples Per Iteration for ES Random Forest')
plt.xlabel('Iterations')
plt.ylabel('Value')
plt.bar(mis_barplotx.index, mis_barplotx.values)
plt.figure()
plt.show()
###Cumulative Mean Accuracy for Enose Random Forest Classification### 
cum_meanESrf=[]
for i in range(len(accuracy_100ESrf)):
    meanESrf=statistics.mean(accuracy_100ESrf[0:i+1])
    cum_meanESrf.append(meanESrf)
print("cumulative is:",cum_meanESrf)
total=len(cum_meanESrf)
####Plot accuracy vs cumulative mean####
plt.plot(cum_meanESrf)
plt.title('Cumulative Mean over 100 iterations for Enose Random Forest')
plt.xlabel('Iteration')
plt.ylabel('Cumulative Mean')
plt.figure()
plt.show()

####Classification Models for HPLC and sensory data###
merge_sensory_HPLC.set_index('Sample', inplace=True)
print(merge_sensory_HPLC)
HPLC_sense=pd.DataFrame(merge_sensory_HPLC)
print(HPLC_sense)
X_hplcKnnclass = HPLC_sense.drop('sensory', axis=1)
y_hplcKnnclass = HPLC_sense['sensory']

###KNN classification for HPLC dataframe### 
X_trainhplcknnclass, X_testhplcknnclass, y_trainhplcknnclass, y_testhplcknnclass = train_test_split(X_hplcKnnclass, y_hplcKnnclass,test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainhplcKnnclass = scaler.fit_transform(X_trainhplcknnclass)
X_testhplcKnnclass = scaler.transform(X_testhplcknnclass)
knn = KNeighborsClassifier(n_neighbors=10, weights='distance', algorithm='auto', leaf_size=150, p=1)
knn.fit(X_trainhplcKnnclass, y_trainhplcknnclass)
y_predhplcknnClass=knn.predict(X_testhplcKnnclass)
ConfusionMatrixDisplay(confusion_matrix(y_testhplcknnclass,y_predhplcknnClass)).plot()
plt.grid(False)
plt.show()
accuracyhplcknnclass = accuracy_score(y_testhplcknnclass, y_predhplcknnClass)
print("Accuracyhplc:", accuracyhplcknnclass)
###100 iterations for ES KNN HPLC####
accuracy_100HPLCESKNN=[]
misclassified_resultsHPLCESKNN=[]
for i in range (100):
    HPLC_sense=pd.DataFrame(merge_sensory_HPLC)
    X_hplc = HPLC_sense.drop('sensory', axis=1)
    y_hplc = HPLC_sense['sensory']
    X_trainhplcknnclass, X_testhplcknnclass, y_trainhplcknnclass, y_testhplcknnclass = train_test_split(X_hplcKnnclass, y_hplcKnnclass,test_size=0.3, random_state=100)
    scaler = StandardScaler()
    X_trainhplcKnnclass = scaler.fit_transform(X_trainhplcknnclass)
    X_testhplcKnnclass = scaler.transform(X_testhplcknnclass)
    knn = KNeighborsClassifier(n_neighbors=10, weights='distance', algorithm='auto', leaf_size=150, p=1)
    knn.fit(X_trainhplcKnnclass, y_trainhplcknnclass)
    y_predhplcknnClass=knn.predict(X_testhplcKnnclass)
    accuracy_100Hplc=accuracy_score(y_testhplcknnclass,y_predhplcknnClass)
    accuracy_100HPLCESKNN.append(accuracy_100Hplc)
    misclassified_idxhplcknn = np.where(y_testhplcknnclass != y_predhplcknnClass)[0]
    if len(misclassified_idxhplcknn) > 0:
        for idx in misclassified_idxhplcknn:
            misclassified_resultsHPLCESKNN.append({
                'iteration': i,
                'test_index': y_testhplcknnclass.index[idx],  # Original index in the dataset
                'true_label': y_testhplcknnclass.iloc[idx],
                'predicted_label': y_predhplcknnClass[idx],
                'features': X_testhplcKnnclass[idx].tolist()  # Scaled features
            })
    misclassified_dfhplcknnclass = pd.DataFrame(misclassified_resultsHPLCESKNN)
print("Accuracy over 100 runs:")
print(f"Mean Accuracy: {np.mean(accuracy_100HPLCESKNN):.4f}")
print(f"Std Accuracy: {np.std(accuracy_100HPLCESKNN):.4f}")
print(f"Min Accuracy: {np.min(accuracy_100HPLCESKNN):.4f}")
print(f"Max Accuracy: {np.max(accuracy_100HPLCESKNN):.4f}")
print("\nNumber of misclassified samples across all runs:", len(misclassified_dfhplcknnclass))
print("\nMisclassified Samples (first 5 rows):")
print(misclassified_dfhplcknnclass.head())
print("100 iterations HPLC_ESKNN:",accuracy_100HPLCESKNN)
####Misclassified Samples Plot##
mis_barplotHPLC=misclassified_dfhplcknnclass.groupby('iteration').size()
plt.title('Number of Misclassified Samples Per Iteration for KNN HPLC')
plt.xlabel('Iterations')
plt.ylabel('Value')
plt.bar(mis_barplotHPLC.index, mis_barplotHPLC.values)
plt.figure()
plt.show()
#####Cumulative Mean Accuracy for KNN HPLC dataset####
cum_mean_knnhplc=[]
for i in range(len(accuracy_100HPLCESKNN)):
    mean_knnhplc = statistics.mean(accuracy_100HPLCESKNN[0:i+1])
    cum_mean_knnhplc.append(mean_knnhplc)
print("cumulative mean:",cum_mean_knnhplc)
total=len(cum_mean_knnhplc)
plt.plot(cum_mean_knnhplc)
plt.title('Cumulative Mean for HPLC KNN 100 Iterations')
plt.xlabel('Iterations')
plt.ylabel('Cumulative Mean')
plt.figure()
plt.show()

####RF classification for HPLC###
HPLC_sense=pd.DataFrame(merge_sensory_HPLC)
X_hplcrf = HPLC_sense.drop('sensory', axis=1)
y_hplcrf = HPLC_sense['sensory']
X_trainhplcrfclass, X_testhplcrfclass, y_trainhplcrfclass, y_testhplcrfclass = train_test_split(X_hplcrf, y_hplcrf, 
                                                            test_size=0.3, random_state=100)
rfhplcClass=RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_split= 3, min_samples_leaf=3)
X_trainhplcrfclass = scaler.fit_transform(X_trainhplcrfclass)
X_testhplcrfclass = scaler.transform(X_testhplcrfclass)
rfhplcClass.fit(X_trainhplcrfclass,y_trainhplcrfclass)
y_predhplcrfclass=rfhplcClass.predict(X_testhplcrfclass)
accuracy_hplcrfclass = accuracy_score(y_testhplcrfclass,y_predhplcrfclass)
print("Accuracy:",accuracy_hplcrfclass)
ConfusionMatrixDisplay(confusion_matrix(y_testhplcrfclass,y_predhplcrfclass)).plot()
plt.grid(False)
plt.show()
accuracy_100hplcrfclass=[]
misclassified_resultshplcrfclass=[]
for i in range (100):
    HPLC_sense=pd.DataFrame(merge_sensory_HPLC)
    X_hplcrf = HPLC_sense.drop('sensory', axis=1)
    y_hplcrf = HPLC_sense['sensory']
    X_trainhplcrfclass, X_testhplcrfclass, y_trainhplcrfclass, y_testhplcrfclass = train_test_split(X_hplcrf, y_hplcrf, 
                                                            test_size=0.3, random_state=100)
    rfhplcClass=RandomForestClassifier(n_estimators=150, max_depth=3, min_samples_split= 3, min_samples_leaf=3)
    X_trainhplcrfclass = scaler.fit_transform(X_trainhplcrfclass)
    X_testhplcrfclass = scaler.transform(X_testhplcrfclass)
    rfhplcClass.fit(X_trainhplcrfclass,y_trainhplcrfclass)
    y_predhplcrfclass=rfhplcClass.predict(X_testhplcrfclass)
    accuracy_hplcrfclass = accuracy_score(y_testhplcrfclass,y_predhplcrfclass)
    accuracy_100hplcrfclass.append(accuracy_hplcrfclass)
    misclassified_idxhplcrf = np.where(y_testhplcrfclass != y_predhplcrfclass)[0]
    if len(misclassified_idxhplcrf) > 0:
        for idx in misclassified_idxhplcrf:
            misclassified_resultshplcrfclass.append({
                'iteration': i,
                'test_index': y_testhplcrfclass.index[idx],  # Original index in the dataset
                'true_label': y_testhplcrfclass.iloc[idx],
                'predicted_label': y_predhplcrfclass[idx],
                'features': X_testhplcrfclass[idx].tolist()  # Scaled features
            })
        misclassified_dfhplcrf = pd.DataFrame(misclassified_resultshplcrfclass)
print("Accuracy:",accuracy_hplcrfclass)
print("Accuracy over 100 runs:")
print(f"Mean Accuracy: {np.mean(accuracy_100hplcrfclass):.4f}")
print(f"Std Accuracy: {np.std(accuracy_100hplcrfclass):.4f}")
print(f"Min Accuracy: {np.min(accuracy_100hplcrfclass):.4f}")
print(f"Max Accuracy: {np.max(accuracy_100hplcrfclass):.4f}")
print("\nNumber of misclassified samples across all runs:", len(misclassified_dfhplcrf))
print("\nMisclassified Samples (first 5 rows):")
print(misclassified_dfhplcrf.head())
print("100 HPLC RF Accuracy:", accuracy_100hplcrfclass)
####Misclassified Samples Plot####
misclassified_dfhplcrf = pd.DataFrame(misclassified_resultshplcrfclass)
mis_barplotHPLCRF=misclassified_dfhplcrf.groupby('iteration').size()
plt.title('Number of Misclassified Samples Per Iteration for RF HPLC')
plt.xlabel('Iterations')
plt.ylabel('Value')
plt.bar(mis_barplotHPLCRF.index, mis_barplotHPLCRF.values)
plt.figure()
plt.show()
#####Cumulative Mean Accuracy Calculation and Plot###
cum_mean_hplcsrf=[]
for i in range(len(accuracy_100hplcrfclass)):
    mean_hplcrf = statistics.mean(accuracy_100hplcrfclass[0:i+1])
    cum_mean_hplcsrf.append(mean_hplcrf)
print("cumulative mean:",cum_mean_hplcsrf)
total=len(cum_mean_hplcsrf)
plt.plot(cum_mean_hplcsrf)
plt.title('Cumulative Mean for 100 Iterations for RF HPLC')
plt.xlabel('Iterations')
plt.ylabel('Cumulative Mean Values')
plt.figure()
plt.show()



#####Regression Models: Enose/HPLC and Bacteria####
####KNN Regression for Enose and Bacterial Data (TVC)###
merge_enose_bact=pd.merge(df_enose, df_Bacteria, on='Sample')
merge_enose_bact.set_index('Sample', inplace=True)
enose_bact=pd.DataFrame(merge_enose_bact)
print(enose_bact)
X_enoseKreg = enose_bact.drop('TVC', axis=1)
y_enoseKreg = enose_bact['TVC']
X_trainenoseKreg, X_testenoseKreg, y_trainenoseKreg, y_testenoseKreg = train_test_split(X_enoseKreg, y_enoseKreg, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainenoseKreg = scaler.fit_transform(X_trainenoseKreg)
X_testenoseKreg = scaler.transform(X_testenoseKreg)
neigh=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh.fit(X_trainenoseKreg,y_trainenoseKreg)
y_predenoseKreg=neigh.predict(X_testenoseKreg)
print("RMSEenoseKreg:",mean_squared_error(y_testenoseKreg,y_predenoseKreg))
print("R-squaredenoseKreg:", r2_score(y_testenoseKreg,y_predenoseKreg))
###100 Iterations for KNN Regression###
RMSE_KNNTVC=[]
R_SquaredKNNTVC=[]
for i in range (100):
    enose_bacttvc=pd.DataFrame(merge_enose_bact)
    X_enosebactTVC = enose_bacttvc.drop('TVC', axis=1)
    y_enosebactTVC = enose_bacttvc['TVC']
    X_trainknnTVC, X_testknnTVC, y_trainknnTVC, y_testknnTVC = train_test_split(X_enosebactTVC, y_enosebactTVC, 
                                                            test_size=0.3, random_state=i)
    X_trainEBTVCknn = scaler.fit_transform(X_trainknnTVC)
    X_testEBTVCknn = scaler.transform(X_testknnTVC)
    neigh_100=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
    neigh_100.fit(X_trainEBTVCknn,y_trainknnTVC)
    y_predEBTVCknn=neigh_100.predict(X_testEBTVCknn)
    RMSE_knnreg=np.sqrt(mean_squared_error(y_testknnTVC,y_predEBTVCknn))
    R_Squaredknnreg=r2_score(y_testknnTVC,y_predEBTVCknn)
    RMSE_KNNTVC.append(RMSE_knnreg)
    R_SquaredKNNTVC.append(R_Squaredknnreg)
print("Optimal RMSE:", RMSE_KNNTVC)
print("RSquared Value:", R_SquaredKNNTVC)
###plot best RMSE###
best_indexknnregTVC=RMSE_KNNTVC.index(min(RMSE_KNNTVC))
print("BI:",best_indexknnregTVC)
best_R2_knnregTVC=R_SquaredKNNTVC.index(max(R_SquaredKNNTVC))
print(best_R2_knnregTVC)
best_r2_value = R_SquaredKNNTVC[49]
print(best_r2_value)
X_enoseKreg = enose_bact.drop('TVC', axis=1)
y_enoseKreg = enose_bact['TVC']
X_trainenoseKreg, X_testenoseKreg, y_trainenoseKreg, y_testenoseKreg = train_test_split(X_enoseKreg, y_enoseKreg, 
                                                                                     test_size=0.3, random_state=49)
scaler = StandardScaler()
X_trainenoseKreg = scaler.fit_transform(X_trainenoseKreg)
X_testenoseKreg = scaler.transform(X_testenoseKreg)
neigh=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh.fit(X_trainenoseKreg,y_trainenoseKreg)
y_predenoseKreg=neigh.predict(X_testenoseKreg)
slope, intercept = np.polyfit(y_predenoseKreg,y_testenoseKreg , 1)
line = slope * y_predenoseKreg + intercept

plt.scatter(y_predenoseKreg,y_testenoseKreg, color='blue')
plt.title('Optimal Model for TVC KNN Enose')
plt.xlabel('Predicted Value')
plt.ylabel('Observed Value')
plt.plot(y_predenoseKreg, line, color='red')
plt.show()

###Enose and Pseudomonads KNN regression###
X_enoseKreg = enose_bact.drop('Pseudomonads', axis=1)
y_enoseKreg = enose_bact['Pseudomonads']
X_trainenoseKreg, X_testenoseKreg, y_trainenoseKreg, y_testenoseKreg = train_test_split(X_enoseKreg, y_enoseKreg, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainenoseKreg = scaler.fit_transform(X_trainenoseKreg)
X_testenoseKreg = scaler.transform(X_testenoseKreg)
neigh=KNeighborsRegressor(n_neighbors=5, weights='distance', algorithm='kd_tree', leaf_size=80)
neigh.fit(X_trainenoseKreg,y_trainenoseKreg)
y_predenoseKreg=neigh.predict(X_testenoseKreg)
print("RMSEenosePseuKreg:",np.sqrt(mean_squared_error(y_testenoseKreg,y_predenoseKreg)))
print("R-squaredenosePseuKreg:", r2_score(y_testenoseKreg,y_predenoseKreg))
####100 Iterations for Pseudomonas###
RMSE_KNNPseu=[]
R_SquaredKNNPseu=[]
for i in range (100):
    enose_bactpseu=pd.DataFrame(merge_enose_bact)
    X_enosebactPseu = enose_bactpseu.drop('Pseudomonads', axis=1)
    y_enosebactPseu = enose_bactpseu['Pseudomonads']
    X_trainknnPseu, X_testknnPseu, y_trainknnPseu, y_testknnPseu = train_test_split(X_enosebactPseu, y_enosebactPseu, 
                                                            test_size=0.3, random_state=i)
    X_trainEBPseuknn = scaler.fit_transform(X_trainknnPseu)
    X_testEBPseuknn = scaler.transform(X_testknnPseu)
    neigh_100=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
    neigh_100.fit(X_trainEBPseuknn,y_trainknnPseu)
    y_predEBPseuknn=neigh_100.predict(X_testEBPseuknn)
    RMSE_knnregPseu=np.sqrt(mean_squared_error(y_testknnPseu,y_predEBPseuknn))
    R_SquaredknnregPseu=r2_score(y_testknnPseu,y_predEBPseuknn)
    RMSE_KNNPseu.append(RMSE_knnregPseu)
    R_SquaredKNNPseu.append(R_SquaredknnregPseu)
print("Optimal RMSEPseu:", RMSE_KNNPseu)
###Plot best RMSE for Enose Pseudomonas###
best_indexknnregPseu=RMSE_KNNPseu.index(min(RMSE_KNNPseu))
print("BI:",best_indexknnregPseu)
best_R2_knnregPseu=R_SquaredKNNPseu.index(max(R_SquaredKNNPseu))
print(best_R2_knnregPseu)
best_r2_valueknnpseu = R_SquaredKNNPseu[79]
best_RMSE_knnpseu=RMSE_KNNPseu[24]
print(best_RMSE_knnpseu)
print("best Rsquared:",best_r2_valueknnpseu)

X_enoseKregPseu = enose_bact.drop('Pseudomonads', axis=1)
y_enoseKregPseu = enose_bact['Pseudomonads']
X_trainenoseKregPseu, X_testenoseKregPseu, y_trainenoseKregPseu, y_testenoseKregPseu = train_test_split(X_enoseKregPseu, y_enoseKregPseu, 
                                                                                     test_size=0.3, random_state=24)
scaler = StandardScaler()
X_trainenoseKregPseu = scaler.fit_transform(X_trainenoseKregPseu)
X_testenoseKregPseu = scaler.transform(X_testenoseKregPseu)
neighenosePseu=KNeighborsRegressor(n_neighbors=5, weights='distance', algorithm='kd_tree', leaf_size=80)
neighenosePseu.fit(X_trainenoseKregPseu,y_trainenoseKregPseu)
y_predenoseKregPseu=neighenosePseu.predict(X_testenoseKregPseu)
slope, intercept = np.polyfit(y_predenoseKregPseu,y_testenoseKregPseu , 1)
linePseu = slope * y_predenoseKregPseu + intercept
plt.scatter(y_predenoseKregPseu,y_testenoseKregPseu, color='blue')
plt.title('Optimal Model for Pseudomonas KNN Enose')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predenoseKregPseu, linePseu, color='red')
plt.show()

#  #####RF Regression Enose Bacteria (TVC)###
XenoseRFreg = enose_bact.drop('TVC', axis=1)
yenoseRFreg = enose_bact['TVC']
X_trainenoserfreg, X_testenoserfreg, y_trainenoserfreg, y_testenoserfreg = train_test_split(XenoseRFreg, 
                                                                                         yenoseRFreg, test_size=0.3, 
                                                                                          random_state=100)
scaler = StandardScaler()
X_trainenoserfreg = scaler.fit_transform(X_trainenoserfreg)
X_testenoserfreg = scaler.transform(X_testenoserfreg)
EnoseRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
EnoseRF_reg.fit(X_trainenoserfreg, y_trainenoserfreg)
y_predenoserfreg=EnoseRF_reg.predict(X_testenoserfreg)
print("RMSEenoserf:",np.sqrt(mean_squared_error(y_testenoserfreg,y_predenoserfreg)))
print("R-squaredenoserf:", r2_score(y_testenoserfreg,y_predenoserfreg))

###TVC 100 iterations###
RMSE_RFTVC=[]
R_SquaredRFTVC=[]
for i in range (100):
    enose_bact=pd.DataFrame(merge_enose_bact)
    X_enosebactTVCrf = enose_bact.drop('TVC', axis=1)
    y_enosebactTVCrf = enose_bact['TVC']
    X_trainEBrf, X_testEBrf, y_trainEBrf, y_testEBrf = train_test_split(X_enosebactTVCrf, y_enosebactTVCrf, 
                                                            test_size=0.3, random_state=i)
    X_trainEBrf = scaler.fit_transform(X_trainEBrf)
    X_testEBrf = scaler.transform(X_testEBrf)
    EnoseRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                             max_depth=5)
    EnoseRF_reg.fit(X_trainEBrf, y_trainEBrf)
    y_predenoserfreg=EnoseRF_reg.predict(X_testEBrf)
    RMSE_TVCRFreg=np.sqrt(mean_squared_error(y_testEBrf, y_predenoserfreg))
    RSquared_rfregTVC=r2_score(y_testEBrf,y_predenoserfreg)
    R_SquaredRFTVC.append(RSquared_rfregTVC)
    RMSE_RFTVC.append(RMSE_TVCRFreg)    
print("Optimal RMSETVCRf:", RMSE_RFTVC)

####Plot Optimal RMSE for RF TVC###
best_indexRFregTVC=RMSE_RFTVC.index(min(RMSE_RFTVC))
best_RsquaredRFTVC=R_SquaredRFTVC.index(max(R_SquaredRFTVC))
print('BI RMSE:', best_indexRFregTVC)
best_indexRFTVCvalue=RMSE_RFTVC[22]
print(best_indexRFTVCvalue)



XenoseRFreg = enose_bact.drop('TVC', axis=1)
yenoseRFreg = enose_bact['TVC']
X_trainenoserfreg, X_testenoserfreg, y_trainenoserfreg, y_testenoserfreg = train_test_split(XenoseRFreg, 
                                                                                         yenoseRFreg, test_size=0.3, 
                                                                                          random_state=8)
scaler = StandardScaler()
X_trainenoserfreg = scaler.fit_transform(X_trainenoserfreg)
X_testenoserfreg = scaler.transform(X_testenoserfreg)
EnoseRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
EnoseRF_reg.fit(X_trainenoserfreg, y_trainenoserfreg)
y_predenoserfreg=EnoseRF_reg.predict(X_testenoserfreg)
slope, intercept = np.polyfit(y_predenoserfreg,y_testenoserfreg , 1)
lineTVC = slope * y_predenoserfreg + intercept
plt.scatter(y_predenoserfreg,y_testenoserfreg, colorizer='blue')
plt.title('Optimal Model for Enose RF TVC')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predenoserfreg, lineTVC, color='red')
plt.show()
#####RF Regression Enose Bacteria (Pseudomonads)####
XenoseRFreg = enose_bact.drop('Pseudomonads', axis=1)
yenoseRFreg = enose_bact['Pseudomonads']
X_trainenoserfreg, X_testenoserfreg, y_trainenoserfreg, y_testenoserfreg = train_test_split(XenoseRFreg, 
                                                                                        yenoseRFreg, test_size=0.3, 
                                                                                        random_state=100)
scaler = StandardScaler()
X_trainenoserfreg = scaler.fit_transform(X_trainenoserfreg)
X_testenoserfreg = scaler.transform(X_testenoserfreg)
EnoseRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                             max_depth=5)
EnoseRF_reg.fit(X_trainenoserfreg, y_trainenoserfreg)
y_predenoserfreg=EnoseRF_reg.predict(X_testenoserfreg)
print("RMSE Enose rf pseu:",np.sqrt(mean_squared_error(y_testenoserfreg,y_predenoserfreg)))
print("R-squaredEnoserfpseu:", r2_score(y_testenoserfreg,y_predenoserfreg))

####100 iterations for Pseudomonas###
RMSE_RFPSeu=[]
R_SquaredRFPSeu=[]
for i in range (100):
    enose_bact=pd.DataFrame(merge_enose_bact)
    X_enosebactPseurf = enose_bact.drop('Pseudomonads', axis=1)
    y_enosebactPseurf = enose_bact['Pseudomonads']
    X_trainEBrf, X_testEBrf, y_trainEBrf, y_testEBrf = train_test_split(X_enosebactPseurf, y_enosebactPseurf, 
                                                            test_size=0.3, random_state=i)
    X_trainEBrf = scaler.fit_transform(X_trainEBrf)
    X_testEBrf = scaler.transform(X_testEBrf)
    EnoseRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                             max_depth=5)
    EnoseRF_reg.fit(X_trainEBrf, y_trainEBrf)
    y_predenoserfreg=EnoseRF_reg.predict(X_testEBrf)
    RMSE_PseuRFreg=np.sqrt(mean_squared_error(y_testEBrf, y_predenoserfreg))
    RSquared_rfregPseu=r2_score(y_testEBrf,y_predenoserfreg)
    R_SquaredRFPSeu.append(RSquared_rfregPseu)
    RMSE_RFPSeu.append(RMSE_PseuRFreg)    
print("Optimal RMSEPseuRf:", RMSE_RFPSeu)

####Best RMSE for Pseudomonas###
best_indexRFregPseu=RMSE_RFPSeu.index(min(RMSE_RFPSeu))
print("BI:",best_indexRFregPseu)
best_indexRFsquaredTVCRF=R_SquaredRFPSeu.index(max(R_SquaredRFPSeu))
print('RS:',best_indexRFsquaredTVCRF)

XenoseRFregPseu = enose_bact.drop('Pseudomonads', axis=1)
yenoseRFregPseu = enose_bact['Pseudomonads']
X_trainenoserfregPseu, X_testenoserfregPseu, y_trainenoserfregPseu, y_testenoserfregPseu = train_test_split(XenoseRFregPseu, 
                                                                                         yenoseRFregPseu, test_size=0.3, 
                                                                                          random_state=56)
scaler = StandardScaler()
X_trainenoserfregPseu = scaler.fit_transform(X_trainenoserfregPseu)
X_testenoserfregPseu = scaler.transform(X_testenoserfregPseu)
EnoseRF_regPseu=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
EnoseRF_regPseu.fit(X_trainenoserfregPseu, y_trainenoserfregPseu)
y_predenoserfregPseu=EnoseRF_regPseu.predict(X_testenoserfregPseu)
slope, intercept = np.polyfit(y_predenoserfregPseu,y_testenoserfregPseu, 1)
linePseu = slope * y_predenoserfregPseu + intercept
plt.scatter(y_predenoserfregPseu,y_testenoserfregPseu, color='blue')
plt.title('Optimal Model for Enose RF Pseudomonas')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predenoserfregPseu, linePseu, color='red')
plt.show()

#####KNN regression for HPLC####
merge_HPLC_bact=pd.merge(df_HPLC, df_Bacteria, on='Sample')
merge_HPLC_bact.set_index('Sample', inplace=True)
HPLC_bact=pd.DataFrame(merge_HPLC_bact)
print(HPLC_bact)

X_hplctvc = HPLC_bact.drop('TVC', axis=1)
y_hpltvc = HPLC_bact['TVC']
X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainhplctvcKreg = scaler.fit_transform(X_trainhplctvc)
X_testhplctvcKreg = scaler.transform(X_testhplctvc)
neigh=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh.fit(X_trainhplctvcKreg,y_trainenoseKreg)
y_predhplcKreg=neigh.predict(X_testhplctvcKreg)
print("RMSEHplcTVCKreg:",np.sqrt(mean_squared_error(y_testenoseKreg,y_predhplcKreg)))
print("R-squaredhplcTVCKreg:", r2_score(y_testenoseKreg,y_predhplcKreg))
####KNN Reg Pseudomonas HPLC###
X_hplctvc = HPLC_bact.drop('Pseudomonads', axis=1)
y_hpltvc = HPLC_bact['Pseudomonads']
X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainhplctvcKreg = scaler.fit_transform(X_trainhplctvc)
X_testhplctvcKreg = scaler.transform(X_testhplctvc)
neigh=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh.fit(X_trainhplctvcKreg,y_trainenoseKreg)
y_predhplcKreg=neigh.predict(X_testhplctvcKreg)
print("RMSEHplcPseuKreg:",mean_squared_error(y_testenoseKreg,y_predhplcKreg))
print("R-squaredHplcPseuKreg:", r2_score(y_testenoseKreg,y_predhplcKreg))
####100 Iterations for TVC/HPLC Kreg dataset####
RMSE_HPLCknnTVC=[]
RSquare_HPLCknnTVC=[]
for i in range (100):
    HPLC_bact=pd.DataFrame(merge_HPLC_bact)
    X_hplctvc = HPLC_bact.drop('TVC', axis=1)
    y_hpltvc = HPLC_bact['TVC']
    X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=i)
    scaler = StandardScaler()
    X_trainhplctvcKreg = scaler.fit_transform(X_trainhplctvc)
    X_testhplctvcKreg = scaler.transform(X_testhplctvc)
    neigh=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
    neigh.fit(X_trainhplctvcKreg,y_trainhplctvc)
    y_predhplcKregTVC=neigh.predict(X_testhplctvcKreg)
    RMSE_knnregHPLC_TVC=np.sqrt(mean_squared_error(y_testhplctvc,y_predhplcKregTVC))
    R_squaredHplcKNN_TVC=r2_score(y_testhplctvc,y_predhplcKregTVC)
    RMSE_HPLCknnTVC.append(RMSE_knnregHPLC_TVC)
    RSquare_HPLCknnTVC.append(R_squaredHplcKNN_TVC)
print("Optimal RMSE_HPLCTVC:", RMSE_HPLCknnTVC)
####Best RMSE Value for TVC/HPLC knn Regression###
best_indexknnregTVCHPLC=RMSE_HPLCknnTVC.index(min(RMSE_HPLCknnTVC))
print("BI:", best_indexknnregTVCHPLC)
XKNNregTVChplc = HPLC_bact.drop('TVC', axis=1)
yKNNregTVChplc = HPLC_bact['TVC']
X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(XKNNregTVChplc,yKNNregTVChplc, 
                                                                                     test_size=0.3, random_state=80)
scaler = StandardScaler()
X_trainhplctvcKreg = scaler.fit_transform(X_trainhplctvc)
X_testhplctvcKreg = scaler.transform(X_testhplctvc)
neigh_hplc_tvc=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh_hplc_tvc.fit(X_trainhplctvcKreg, y_trainhplctvc)
y_predhplcKregTVC=neigh.predict(X_testhplctvcKreg)
slopeTVCHplc, interceptTVChplc = np.polyfit(y_predhplcKregTVC,y_testhplctvc, 1)
lineTVCHplc=slopeTVCHplc * y_predhplcKregTVC + interceptTVChplc
plt.scatter(y_predhplcKregTVC,y_testhplctvc, colorizer='blue')
plt.title('Optimal Model HPLC KNN for TVC')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predhplcKregTVC, lineTVCHplc, color='red')
plt.show()
####100 Iterations for Pseudomonas/HPLC Kreg dataset#####
RMSE_HPLCknnPseu=[]
R_squaredHplcKNN_Pseu=[]
for i in range (100):
    HPLC_bact=pd.DataFrame(merge_HPLC_bact)
    X_hplcPseu = HPLC_bact.drop('Pseudomonads', axis=1)
    y_hplcPseu = HPLC_bact['Pseudomonads']
    X_trainhplcPseu, X_testhplcPseu, y_trainhplcPseu, y_testhplcPseu = train_test_split(X_hplcPseu, y_hplcPseu, 
                                                                                     test_size=0.3, random_state=i)
    scaler = StandardScaler()
    X_trainhplcPseuKreg = scaler.fit_transform(X_trainhplcPseu)
    neigh_hplcPseu=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
    neigh_hplcPseu.fit(X_trainhplcPseuKreg,y_trainhplcPseu)
    y_predhplcKregPseu=neigh.predict(X_testhplcPseu)
    RMSE_knnregHPLC_Pseu=np.sqrt(mean_squared_error(y_testhplcPseu,y_predhplcKregPseu))
    R_squaredHPLCKNN_Pseu=r2_score(y_testhplcPseu,y_predhplcKregPseu)
    RMSE_HPLCknnPseu.append(RMSE_knnregHPLC_Pseu)
    R_squaredHplcKNN_Pseu.append(R_squaredHPLCKNN_Pseu)
print("Optimal RMSE_KNNHplcPseu:", RMSE_HPLCknnPseu)
####Best RMSE Value for Pseu/HPLC knn Regression###
best_indexknnregPseuHPLC=RMSE_HPLCknnPseu.index(min(RMSE_HPLCknnPseu))
print("BI:", best_indexknnregPseuHPLC)
HPLC_bact=pd.DataFrame(merge_HPLC_bact)
X_hplcPseu = HPLC_bact.drop('Pseudomonads', axis=1)
y_hplcPseu = HPLC_bact['Pseudomonads']
X_trainhplcPseu, X_testhplcPseu, y_trainhplcPseu, y_testhplcPseu = train_test_split(X_hplcPseu, y_hplcPseu, 
                                                                                     test_size=0.3, random_state=42)
scaler = StandardScaler()
X_trainhplcPseuKreg = scaler.fit_transform(X_trainhplcPseu)
neigh_hplcPseu=KNeighborsRegressor(n_neighbors=3, weights='uniform', algorithm='auto')
neigh_hplcPseu.fit(X_trainhplcPseuKreg,y_trainhplcPseu)
y_predhplcKregPseu=neigh.predict(X_testhplcPseu)
slopePseuHplc, interceptPseuhplc =np.polyfit(y_predhplcKregPseu,y_testhplcPseu, 1)
linePseuHplc=slopePseuHplc * y_predhplcKregPseu + interceptPseuhplc
plt.scatter(y_predhplcKregPseu,y_testhplcPseu, colorizer='blue')
plt.title('Optimal Model for HPLC KNN Pseudomonas')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predhplcKregPseu, linePseuHplc, color='red')
plt.show()

#####Random Forest HPLC Regression####
merge_HPLC_bact=pd.merge(df_HPLC, df_Bacteria, on='Sample')
merge_HPLC_bact.set_index('Sample', inplace=True)
HPLC_bact=pd.DataFrame(merge_HPLC_bact)
print(HPLC_bact)

X_hplctvc = HPLC_bact.drop('TVC', axis=1)
y_hpltvc = HPLC_bact['TVC']
X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainhplcTVCrfreg = scaler.fit_transform(X_trainhplctvc)
X_testhplcTVCrfreg = scaler.transform(X_testhplctvc)
HPLCRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
HPLCRF_reg.fit(X_trainhplcTVCrfreg, y_trainhplctvc)
y_predhplctvcrfreg=HPLCRF_reg.predict(X_testhplcTVCrfreg)
print("RMSEhplctvcrf:",mean_squared_error(y_testhplctvc,y_predhplctvcrfreg))
print("R-squaredhplctvcrf:", r2_score(y_testhplctvc,y_predhplctvcrfreg))
###100 iterations for HPLC RF TVC####
RMSE_HPLCTVC_RF=[]
R_SquaredHPLCTVC_RF=[]
for i in range (100):
    HPLC_bact=pd.DataFrame(merge_HPLC_bact)
    X_hplctvc = HPLC_bact.drop('TVC', axis=1)
    y_hpltvc = HPLC_bact['TVC']
    X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=i)
    scaler = StandardScaler()
    X_trainhplcTVCrfreg = scaler.fit_transform(X_trainhplctvc)
    X_testhplcTVCrfreg=scaler.transform(X_testhplctvc)
    HPLCRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
    HPLCRF_reg.fit(X_trainhplcTVCrfreg, y_trainhplctvc)
    y_predhplctvcrfreg=HPLCRF_reg.predict(X_testhplcTVCrfreg)
    RMSE_TVCHPLCRFreg=np.sqrt(mean_squared_error(y_testhplctvc,y_predhplctvcrfreg))
    RSquared_TVCHPLCRFReg=r2_score(y_testhplctvc,y_predhplctvcrfreg)
    RMSE_HPLCTVC_RF.append(RMSE_TVCHPLCRFreg)
    R_SquaredHPLCTVC_RF.append(RSquared_TVCHPLCRFReg)
print("OptimalRFRMSEHPLCTVC:", RMSE_HPLCTVC_RF)
print("RFRSquaredHPLCTVC:", R_SquaredHPLCTVC_RF)
####Best RMSE for RF HPLC TVC###
best_RMSERF_HPLCTVC=RMSE_HPLCTVC_RF.index(min(RMSE_HPLCTVC_RF))
print("BI:",best_RMSERF_HPLCTVC)
X_hplctvc = HPLC_bact.drop('TVC', axis=1)
y_hpltvc = HPLC_bact['TVC']
X_trainhplctvc, X_testhplctvc, y_trainhplctvc, y_testhplctvc = train_test_split(X_hplctvc, y_hpltvc, 
                                                                                     test_size=0.3, random_state=85)
scaler = StandardScaler()
X_trainhplcTVCrfreg = scaler.fit_transform(X_trainhplctvc)
X_testhplcTVCrfreg=scaler.transform(X_testhplctvc)
HPLCRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
HPLCRF_reg.fit(X_trainhplcTVCrfreg, y_trainhplctvc)
y_predhplctvcrfreg=HPLCRF_reg.predict(X_testhplcTVCrfreg)
slopeTVCRFHplc, interceptTVCRFhplc =np.polyfit(y_predhplctvcrfreg,y_testhplctvc, 1)
lineTVCRFHplc=slopeTVCRFHplc * y_predhplctvcrfreg + interceptTVCRFhplc
plt.scatter(y_predhplctvcrfreg,y_testhplctvc, color='blue')
plt.title('Optimal Model for HPLC RF TVC')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predhplctvcrfreg, lineTVCRFHplc, color='red')
plt.show()

###Pseudo RF###
merge_HPLC_bact=pd.merge(df_HPLC, df_Bacteria, on='Sample')
merge_HPLC_bact.set_index('Sample', inplace=True)
HPLC_bact=pd.DataFrame(merge_HPLC_bact)
print(HPLC_bact)

X_hplcpseu = HPLC_bact.drop('Pseudomonads', axis=1)
y_hplcpseu = HPLC_bact['Pseudomonads']
X_trainhplcpseu, X_testhplcpseu, y_trainhplcpseu, y_testhplcpseu = train_test_split(X_hplcpseu, y_hplcpseu, 
                                                                                     test_size=0.3, random_state=100)
scaler = StandardScaler()
X_trainhplcPseurfreg = scaler.fit_transform(X_trainhplcpseu)
X_testhplcPseurfreg = scaler.transform(X_testhplcpseu)
HPLCRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
HPLCRF_reg.fit(X_trainhplcPseurfreg, y_trainhplcpseu)
y_predhplcpseurfreg=HPLCRF_reg.predict(X_testhplcPseurfreg)
print("RMSEhplcpseurf:",mean_squared_error(y_testhplcpseu,y_predhplcpseurfreg))
print("R-squaredhplcpseurf:", r2_score(y_testhplcpseu,y_predhplcpseurfreg))
####100 Iterations For Pseudomonas HPLC RF Regression####
RMSE_HPLCPseu_RF=[]
R_SquaredHPLCPseu_RF=[]
for i in range (100):
    HPLC_bact=pd.DataFrame(merge_HPLC_bact)
    X_hplcPseu = HPLC_bact.drop('Pseudomonads', axis=1)
    y_hplcPseu = HPLC_bact['Pseudomonads']
    X_trainhplcpseu, X_testhplcpseu, y_trainhplcpseu, y_testhplcpseu = train_test_split(X_hplcpseu, y_hplcpseu, 
                                                                                     test_size=0.3, random_state=i)
    scaler = StandardScaler()
    X_trainhplcPseurfreg = scaler.fit_transform(X_trainhplcpseu)
    X_testhplcPseurfreg = scaler.transform(X_testhplcpseu)
    HPLCRF_reg=RandomForestRegressor(n_estimators=5, criterion='squared_error', max_depth=5)
    HPLCRF_reg.fit(X_trainhplcPseurfreg, y_trainhplcpseu)
    y_predhplcpseurfreg=HPLCRF_reg.predict(X_testhplcPseurfreg)
    RMSE_PseuHPLCRFreg=np.sqrt(mean_squared_error(y_testhplcpseu,y_predhplcpseurfreg))
    RSquared_PseuHPLCRFReg=r2_score(y_testhplcpseu,y_predhplcpseurfreg)
    RMSE_HPLCPseu_RF.append(RMSE_PseuHPLCRFreg)
    R_SquaredHPLCPseu_RF.append(RSquared_PseuHPLCRFReg)
print("Optimal RMSEHPlcPseuRF:", RMSE_HPLCPseu_RF)
print("RsquaredHPLCPseuRF:", R_SquaredHPLCPseu_RF)
####Best RMSE For Pseudomonas HPLC RF Reg####
best_RMSERF_HPLCPseu=RMSE_HPLCPseu_RF.index(min(RMSE_HPLCPseu_RF))
print("BI:", best_RMSERF_HPLCPseu)
X_hplcPseu = HPLC_bact.drop('Pseudomonads', axis=1)
y_hplcPseu = HPLC_bact['Pseudomonads']
X_trainhplcpseu, X_testhplcpseu, y_trainhplcpseu, y_testhplcpseu = train_test_split(X_hplcpseu, y_hplcpseu, 
                                                                                     test_size=0.3, random_state=71)
scaler = StandardScaler()
X_trainhplcPseurfreg = scaler.fit_transform(X_trainhplcpseu)
X_testhplcPseurfreg = scaler.transform(X_testhplcpseu)
HPLCRF_regPseu=RandomForestRegressor(n_estimators=5, criterion='squared_error', 
                              max_depth=5)
HPLCRF_regPseu.fit(X_trainhplcPseurfreg, y_trainhplcpseu)
y_predhplcpseurfreg=HPLCRF_regPseu.predict(X_testhplcPseurfreg)

slopePseuRFHplc, interceptPseuRFhplc =np.polyfit(y_predhplcpseurfreg,y_testhplcpseu, 1)
linePseuRFHplc=slopePseuRFHplc * y_predhplcpseurfreg + interceptPseuRFhplc
plt.scatter(y_predhplcpseurfreg,y_testhplcpseu, colorizer='blue')
plt.title('Optimal Model for HPLC RF Pseudomonas')
plt.xlabel('Predicted Values')
plt.ylabel('Observed Values')
plt.plot(y_predhplcpseurfreg, linePseuRFHplc, color='red')
plt.show()

###End of Project###
####This commented Code was generated via ChatGpt above is done without the aid of generating code via AI or LLM####


