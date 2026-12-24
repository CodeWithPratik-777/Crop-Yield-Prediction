# Crop Yield Prediction

A Streamlit crop recommendation app. Despite the repository name, the current app ranks crops for the supplied conditions rather than estimating a numerical yield.

## Features
- Recommends three crops using soil nutrients (N, P, K), temperature, humidity, pH and rainfall.
- Looks up weather for a selected Indian district using OpenWeatherMap when configured.
- Provides Gemini-generated crop explanations and advice, with English, Hindi and Marathi options when configured.
## Run locally
1. Clone: `git clone https://github.com/CodeWithPratik-777/Crop-Yield-Prediction.git`
2. Open the project directory: `cd Crop-Yield-Prediction`
3. Install Python dependencies: `pip install -r requirements.txt pandas requests python-dotenv plotly google-generativeai`
4. Optionally create a `.env` file in the project root with `GOOGLE_API_KEY` for Gemini and `WEATHER_API_KEY` for OpenWeatherMap. Do not commit API keys.
5. Run `streamlit run main.py` from the project directory.

The requirements file lists only some app imports; the install command includes additional packages. Dependencies are unpinned, so compatibility with the serialized model may depend on package versions.

## How it works
`main.py` loads `model.pkl` and ranks the model's crop predictions. Displayed scores are normalized across the top three recommendations, not measured crop yields. Weather and generated advice depend on external services; defaults or fallback text are used when those services are unavailable.

## Limitations
This is an exploratory project, not a substitute for local agronomic expertise. Predictions depend on the inputs and model; validate recommendations before making farming decisions.
