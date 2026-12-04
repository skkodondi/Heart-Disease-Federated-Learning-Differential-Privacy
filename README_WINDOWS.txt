HEART DISEASE FL + DP RESEARCH LAB — WINDOWS DEPLOYMENT

CONTENTS
- app.py: Streamlit graphical research application
- heart_disease_uci_combined.csv: supplied 920-record dataset
- requirements.txt: Python dependencies
- run_windows.bat: one-click setup and launch script

REQUIREMENTS
- Windows 10 or Windows 11
- Python 3.10 or 3.11 (64-bit), with "Add Python to PATH" enabled
- Internet connection on first launch to install Python packages

INSTALLATION
1. Extract this ZIP to a normal folder, e.g. C:\Research\Heart_Disease_FL_DP.
2. Install Python 3.11 from https://www.python.org/downloads/windows/ if not already installed.
3. Double-click run_windows.bat.
4. Wait while the virtual environment and packages are installed.
5. Streamlit opens the dashboard in your default browser. If it does not, visit http://localhost:8501.

RUN AGAIN
Open the extracted folder and double-click run_windows.bat. The virtual environment is reused.

RESEARCH WORKFLOW
1. Research overview
2. Dataset explorer — inspect source cohorts, target distribution and missingness
3. Centralized ML — Logistic Regression, SVM, Random Forest and MLP
4. Federated learning — four simulated cohorts and weighted FedAvg
5. Differential privacy — clipping and Gaussian noise
6. Evaluation & exports — compare metrics and download CSV outputs

REPRODUCTION NOTES
- Uses supplied CSV, 80/20 stratified split, random_state=42.
- Uses median imputation and standardization for numeric features.
- Uses most-frequent imputation and one-hot encoding for categorical/binary features.
- Federated clients are the Cleveland, Hungarian, Switzerland and VA source cohorts.
- Standard FedAvg defaults: 100 rounds, 5 local epochs, learning rate 0.1, L2=1e-4.
- Differential privacy experiment clips client updates and adds Gaussian noise.
- This interactive app runs selected settings. It is a presentation interface based on the supplied notebook; run the original notebook's full reproduction assertions separately when exact thesis-table verification is required.

PRIVACY AND CLINICAL LIMITATIONS
This is a research demonstration using a retrospective dataset, not a medical device or validated diagnostic tool. Do not use predictions for patient care.
The clipping-plus-Gaussian-noise demonstration does not by itself prove formal (epsilon, delta)-differential privacy. A formal guarantee requires calibrated noise, privacy accounting and explicit adjacency assumptions.

TROUBLESHOOTING
- "Python not found": reinstall Python and tick Add Python to PATH.
- Port 8501 is busy: close the other Streamlit app, or run `streamlit run app.py --server.port 8502` in the activated environment.
- Package installation fails: check internet access, then run `pip install -r requirements.txt` again from Command Prompt in this folder.
