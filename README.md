# Ledgerline

How does a change in risk preference affect a simulated portfolio? Ledgerline uses historical data for 50 US stocks to connect model scores with allocations, sector weights and backtests.

**Run a comparison.** Keep capital and prediction horizon fixed. Switch from Moderate to Conservative and compare invested capital, cash reserve and sector weights. Download each holdings table before changing settings.

## Start a research session

For a fresh checkout, open PowerShell in this repository with Python 3.12 installed. Run the first three commands once. On later visits, activate the environment again and start the server.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

Open [http://127.0.0.1:8502](http://127.0.0.1:8502). Press Ctrl+C in the server terminal to stop it.

## Read the results

| View | Question |
| --- | --- |
| Allocation | How much capital is invested and where is it concentrated? |
| Model rankings | How did the classifiers perform on held-out observations? |
| Strategy test | How did the strategy compare with momentum and equal weights? |
| Ask the desk | What signals or holdings can the local assistant explain? |
| Event simulator | What does the local handler return for a sample JSON event? |

The first session fits models and can take a minute. Use the bundled data for a repeatable demo. Refreshing data requires a network connection and can change the results. Trades are simulated and backtests describe historical performance.

## Check the implementation

Run `python -m unittest discover -s tests -v` in the activated environment. The suite covers the stock universe, model comparison, allocation constraints, chat and local handlers. The [command line](cli.py) also supports `python cli.py --capital 100000 --risk moderate --chat`.

## Streamlit Community Cloud

Choose branch `main`, entry point `app.py` and Python 3.12. Use the included dataset and leave optional integrations off. The initial model fit can take a minute or longer.

---

Based on [aarushbansal01-beep/signalfolio](https://github.com/aarushbansal01-beep/signalfolio).
