### Project Files

- ```extraction_script.py```: Calls Gemini to extract and formalize information from the datasets in the *raw_dataset/* folder.

- ```generated_dataset/knowledge_base.py```: Generated knowledge base containing nodes, street segments, bike specs, and any closures or restrictions.

- ```search_algorithms.py```: Implements graph construction and BFS, DFS, and UCS.

- ```delivery_scheduler.py```: Uses UCS to evaluate delivery routes against physical, energy, and temporal constraints.

- ```Assgt_3_Report_Funmbi_Akande.pdf```

### How To Run
*Skip to #4 if using the already generated knowledge base.*   

1. Ensure that the required datasets are in ```raw_dataset/```
- NYC_Centerline.csv (download at https://data.cityofnewyork.us/City-Government/Centerline/inkn-q76z/about_data)
- nyc_dot_traffic_advisories.txt
- radcity_5_plus_manual.pdf

2. Install required dependencies: ```pip install -r requirements.txt```

3. Generate the knowledge base with Gemini. This requires a Google Cloud project, Application Default Credentials (ADC) configured, and the correct Google Cloud PROJECTID:   
```
python extraction_script.py --project PROJECTID
```
The knowledge base is saved in ```generated_dataset/knowledge_base.py```

4. (Optional) Run the 3 search algorithms. 
```
python search_algorithms.py
```
The default starting and destination nodes are N47 and N10, respectively. It can also be run with custom nodes e.g.
```
python search_algorithms.py N19 N51
```

5. Run the delivery scheduler:
```
python delivery_scheduler.py
```
