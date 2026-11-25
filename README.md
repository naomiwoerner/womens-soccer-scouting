# Women's Soccer Tactical Fit Finder for the Women's Bundesliga
## README Report

## Project Summary
For my final project I created a Streamlit scouting app that lets users scout 168 field players from the 2023/24 women's Bundesliga season. Users are able to utilize several analysis tools and 16 performance metrics to get information about a player, compare her to other players in the league and utilize the LLM to find the player that fits their teams tactical preferences and receive a full scouting report.

## Purpose and Project Overview
The main purpose of my app is to answer the question, which player profile fits the users tactical requirements and what are that players strength and weaknesses.

For this project I used one Bundesliga season worth of match data that included individual game statistics for every player that touched the field. However, in order to make the output of my analysis reliable, I excluded all players that had less than 600 minutes over the entirety of the season, as one season has 22 match days with a game lasting 90 minutes each, so under 600 minutes over an entire season makes game statistics a lot less reliable, which I will further mention in my app pages section. Setting the cut-off higher than 600 minutes was not an option either because it would cut the available player pool too drastically. Additionally, goalkeepers were excluded, so the dataset now only covers field players. The players were then divided into 5 position groups and were analyzed in 16 different metrics each. 2 metrics were not included in the fit score but are present in the player profiles.

It is important to also mention that I used the 2023/24 Bundesliga season because it is the only free open data season for this league.

## App Pages

**Starting Page, Overview:** As the name says, this page gives a short overview of everything the app can do. Users are able to prompt it for a tactical description of a player they are looking for and the app will then automatically send them to the fit finder tab. It also gives some examples for player styles the user could be looking for. The user can also search the data by player name or club name and see their personal watchlist. Lastly, this page has some season best statistics and some 'fun facts'.

**Fit finder:** The fit finder is the heart of the project it combines the key purpose with the LLM inclusion. It lets the user prompt the Gemini AI with what they find important skills in the player that they are looking to scout, the LLM will then based on the prompt choose the metrics for the search and also how much each metric is weighted, so how important each metric is. The app then shows a shortlist of the top matches to the users search (this does not use the LLM) and outputs a bar chart showing a fitscore and how each player ranks within each metric (also without the LLM). Then on the bottom of the page, the user can pick one of the players that matched the prompt, by default this will be the #1 pick, and let the LLM write a full scouting report for said player. The scouting report includes a short player summary, the players playing type/style, how she fits to the request and what systems it suggest her in as well as how adaptable she is and what weaknesses she has. In the reports, code (not LLM) shows a players key numbers and will raise any limitation concerns, such as limited playing time, mid season club transfers, and reliability of the analyzed metrics. The shortlist and report also link to the players full player profile and lets the user add them to their personal watchlist.

**Player profile:** The player profile starting page shows player cards for each player with some basic season stats, such as club, nationality, goals, assists, minutes, biggest strength and biggest weakness. When opening a player profile, we get an overview of the players season stats and her performance within every performance metric as a table and pizza chart, with information on how she compares to other players. The season tab, shows her minutes for every game day and whether she scored or assisted a goal. Below that every metric can be looked at for every game of the season. The similar players tab then shows players that are similar to the one the user is currently looking at, and lists based on which metrics they are similar. Lastly, the compare tab lets the user compare the selected player with any player in her position group. The two players are then compared in a radar chart in every performance metric and then also side by side in a table to clearly see which player outperforms the other in each metric. Each player can also be added to the watchlist from here.

**Watchlist:** The watchlist tab holds the playercards of all players that were marked with a star for easy access.

**Explore the data:** This tab holds some basic EDA. First there is a scatterplot that lets the user compare any two metrics and filter by position. Secondly, there are boxplots showing the metric distribution, the user can once again select the metric the user wants to look at and it shows one boxplot per position group. Thirdly, I included a reliability graph, which visually explains very well why I chose the 600 minute threshold and lets the user see the reliability of each metric in different minimum minute intervals. Following that, we have a heatmap correlation matrix that shows the correlation between each metric combination both among all players and when looked at position group individually. The teams graph after shows how many points each team got in the season compared to the non-penalty expected goal difference, when hovering over a team, we can also see the actual goal difference they had and whether they under- or overperformed. Lastly, the data quality table holds basic information on how missing data was dealt with.

**About the data:** This tab just holds a short explanation of the data and an explanation of every metric used. Additionally, it holds an informational section on the reliability of the player statistics, an explanation on how the rankings work and how the LLM is used inside the app.


## Data Source and API
This project uses StatsBomb open data (competition 135, season 281), consisting of JSON files that are downloaded with the statsbombpy package, which returns pandas DataFrames. The raw data is saved as parquet and cleaned data goes into the SQLite database and in the data folder under scouting.db. scouting.db is committed, so the app works immediately after cloning, while the raw data is not committed since its downloaded into data/raw/ with:
```
python src/data_loader.py
```
When this app would be used by a club or a league, they would purchase the commercial StatsBomb API key, which would then pull the most up to date data from several leagues and seasons.


## Project Structure
Some of the most important folders for the project are:

**app/** - this is where the pages that show up in the app live (in app/views/) and it builds the starting point for launching the streamlit app. It also holds code that is shared by several pages so it doesn't get doubled.

**src/** - this holds the setup of the data and LLM. It holds the code to download the StatsBomb data, the connection to Gemini with the API Key, and rules for the LLM scouting reports and rules on the rankings that the app produces.

**scripts/** - These are checks that are ran by hand and not in the app, to test whether everything the code does and the statistics the app portrays are correct and back checked with the raw data. scripts/build_db.py also builds scouting.db from the raw data.

**tests/** - runs all check scripts back to back with pytest

**data/** - this folder holds scouting.db where the SQLite database lives that the app reads. watchlist.json is only created in this folder when the user adds a player to their watchlist inside the app.

**docs/** - this folder documents all the design rules that i set throughout creating the app and holds the EDA findings, so that the tests can compare the app output to this file.

**evaluation/** - this holds all fixed tests that are ran to check output.

**results/** - this folder just holds the output of evaluation runs, fact checking and report fixes. The files aren't actively used for anything but are there for documentation and progress purposes.


Other important files include:

**requirements.txt** - holds all the packages with the exact versions used for the project

**.streamlit/secrets.toml.example** - this is just the template for my personal API key file

**.gitignore** - this holds everything that is held out of the Git such as the actual API key and raw data

## Setup and Installation
In order to get the project running the user needs to use Python 3.14. The user then has to clone the repo with the following input into the terminal:
```
git clone https://github.com/naomiwoerner/womens-soccer-scouting.git
cd womens-soccer-scouting
```
Then a virtual environment has to be created and activated through:
```
python3 -m venv .venv
source .venv/bin/activate
```
Lastly, all packages needed to run the app are installed through:
```
pip install -r requirements.txt
```

Optionally, to get the AI written reports, the app needs the users personal API key, the user will get to the template with placeholders to put in their personal key as follows:
```
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```
Then the user must open secrets.toml and paste their personal Gemini key in the appropriate placeholder. It is important for the user to never commit the secrets.toml, thats why it is in .gitignore, in order to prevent leaking the API key. The app does run without the AI and will use the offline templates.

## How to run the App
Run:
```
streamlit run app/app.py
```
The app then opens at localhost:8501.

## LLM Integration
My AI provider is Gemini 3.5 Flash-Lite (free tier) and the integration is based on the idea that the code calculates the actual scores and statistics for each player, the AI then explains and interprets the numbers. The AI is never used to calculate fit scores, rankings, charts, player profiles or the EDA.

**AI Variation 1:** The first spot where AI is used is when the user types in the request for a player the user is looking for, the AI turns the typed request into a position, metrics, weights, and minimum minutes. The AI's answer is validated before becoming visible to the user. Still, the user has the ability to edit all metrics and weights the AI gave from the request.

**AI Variation 2:** The second AI use is the writing of the scouting report. The code calculates all the key numbers, player rankings and the fit score, the AI explains and interprets these numbers. The AI also never uses outside information on the players as individuals, as they cannot be checked and due to the free simple AI chosen could bear a reliability concern. Before the reports become visible to the user they are fact checked, rewritten once in case the checks fail, and if the rewrite fails they fall back to a set template in order to ensure that the user will always receive a report.

Both times AI is used an offline/fail fallback is in place in case the AI fails.

## Evaluation
**AI Variation 1:**

To test how well the AI worked in the app's request parser I ran 22 test requests that are in parser_cases.json 3 times each, so 66 total, to test whether the AI gives the same metrics and weights each run. Out of the 22 requests, only 18 are actually valid requests, the other test whether the output fails when given an invalid request. The test showed group accuracy (target: >= 90%) and quality recall (target: >= 80%) results of 100%, so the AI was able to find a correctly fitting position group and matched requested player qualities well with the given performance metrics. It also did not crash if requests were made that should be refused, this just shows a short explanation as to why the request does not work. Over all 3 rounds, the AI picked the same position group in all 3 runs of the 18 valid requests, and picked the highest weighted metric the same for all 3 runs for 13 out of 18 valid requests. No fall back was needed, all requests were handled by the AI and the results of the evaluation runs can be seen in results/evaluation/gemini_gemini-3.5-flash-lite_2026-11-10/summary.md.

**AI Variation 2**

To evaluate the report output AI gave me, 30 fixed tests are conducted by submitting 30 scouting requests which are located in evaluation/report_cases.json, making the runs comparable.

For my initial report versions, my goal was to have a first draft passing rate of 90%. The first run passed with 100%. Afterwards I made the fact check stricter, making the second run score 87%. After improving what information the model was given, it improved to 100%. The results of the evaluation for the initial report version are in results/evaluation/gemini_gemini-3.5-flash-lite_2026-11-13c/summary.md.

Later on, I reworked my report content and structure which led to report version 2, which is a lot more complex, more informative and truer to real professional scouting reports. The model gained tasks such as interpreting a player's style, system fit and weaknesses without just copying the numbers calculated. The test results for version 2 showed that the user is shown 30 out of 30 requested reports that all passed the fact check, however only 9 were right on the first draft. Technically this failed my expected goal of having a 90% first draft passing rate. Nevertheless, after the AI fixed issues in the draft, 22 AI reports were shown after the rewrite and the other 8 player reports fell back to the template after failing the rewrite. This was a risk I was willing to take for a better report output, especially since after the rewrite a much higher percentage of users still receives an AI written report (73%). Evaluation results are in results/evaluation/report_v2/summary.md.

To rerun the tests use the following line in the projects terminal:
```
python scripts/run_evaluation.py --part all --runs 3
```
Please note that in order for the tests to be successfully run, a Gemini API key is needed as explained in the Setup and Installation Section.

## Verification and Tests
To verify that each section shows accurate data, I have check scripts for every part of the project. The script folder holds 8 check scripts and run_eda.py, each holding a different check and further checks were conducted throughout the projects building progress. tests/test_checks.py will run each test script and show their results, instead of having to run the scripts one by one. The run_eda.py file checks EDA numbers against docs/eda_findings.md.
Additionally, I conducted a fresh clone test to check that the project is fully clonable. This check passed and it ran without a key, so even when the repo is cloned and no API key is added, the app can be used as it will utilize the keyword rules and the offline report templates instead of an AI.

To run the above described tests, use the following command in the project terminal:
For a thorough test that will take approx. 4-5 minutes use:
```
pytest
```
For a quick, few second long test use:
```
pytest -m "not slow"
```
This faster test will skip the four slow checks, which are the app, player profile, report and grounding.

The tests also replace the Gemini API key with the placeholders as given in secrets.toml.example, since it checks the code rather than the AI output. The test is also expected to show one test as 'skipped' because the run_goals_check.py checks the goals against the raw data, which is not downloaded unless the user specifically runs:
```
python src/data_loader.py
```
However, running this is not necessary for the app or the tests to work, since the app runs with the cleaned data, not the raw file.

## Limitations
The most prominent limitation of this project is that it uses data from 2023/24 instead of the most current season, this is because the 23/24 season is the only season for this league where StatsBomb offered free open data.

Another limitation is that there are various different ways to calculate expected non-penalty goals (npxG), so the calculation within the data depends on the StatsBomb model.

Thirdly, since a free tier of the Gemini AI is used, the number of prompts and reports written is limited, which could lead to more template fallbacks than with a paid LLM version.

Lastly, since I am looking at players statistics over a single season, not all metrics have the same reliability, as npxG for example varies a lot more over a single season than pass accuracy %. This is also mentioned inside the app when metrics with low reliability are used for reasoning.

## AI Use and own contributions
Code for this project was written with Claude Code and is therefore shown as Co-Authored commits in GitHub. However, there are several commits early on that do not hold the co-authored line even though they were written by Claude Code. This affects mainly data pipeline commits on November 8th and Player Profile commits between November 14-16. 
My project folder also holds a document called CLAUDE.md, which holds set instructions for Claude Code when it is writing code for the project.

For the process of creating this project, I had Claude also help me create an outline of the steps that needed to be completed and had it fact check any claims I made. I made final decisions and conducted the final browser tests to verify my work.

This README.md is fully written by myself.