# FairWatt

Finds electricity theft in smart-meter readings, limits how many honest homes are wrongly accused, and tests what a theft detector has really learned.

**Live demo:** https://suhanikoul20-gif.github.io/fairwatt/

## What it does

1. **Makes an inspection list with a limit.** You choose how large a share of the list may be honest homes, for example 20%. Conformal p-values and the Benjamini-Hochberg rule then build the longest list that respects the limit on average.
2. **Shows its reasons.** Each score is split into the parts of the meter record that raised or lowered it.
3. **Watches for new tampering.** A second detector learns from simulated tampering, because a detector trained on past cases hardly reacts to it.

## Results

SGCC data: 40,258 homes with recorded use, 3,579 confirmed theft cases, five runs.

![Models](figures/models.png)

| Question | Answer |
|---|---|
| Best model | Boosted trees, AUC 0.866 (average precision 0.541; 0.089 is guessing) |
| Inspection list with a 20% limit | 1,039 homes, 18.6% honest, 846 thefts found |
| How much can be told from gaps in the readings alone? | AUC 0.833, without looking at any electricity use |
| Who is wrongly accused more often? | Under the usual rule, honest homes with gaps in 2016: 18.9 in 1,000, against 5.5 for homes with few gaps |
| Does a detector trained on past cases notice new tampering? | No. It flags 2% to 3% of tampered homes at a 5% false-alert level |
| And one trained on simulated tampering? | 46% to 76% on average, depending on how much is hidden, but it does not find the past cases |
| How fast is tampering noticed? | Slowly: 6% after one month, 24% after three, 69% after six (90% of use hidden) |
| How many honest homes are needed to set the limit? | About 1,000 or more; with 100 the list is usually empty |
| Effect of oversampling before the split (a common mistake) | F1 rises from 0.47 to 0.96 with no real gain |

![Limit](figures/limit.png) ![Tampering](figures/tamper.png)

## Limits

- A place on the list is a reason to check a meter. It is not proof.
- The limit is an average. Single runs with a 10% limit ended between 6.5% and 18.7%.
- The data comes from China, 2014 to 2016. Homes marked honest were not all inspected.
- Tampering is simulated, so real tampering may be harder to catch.

## Run it

```bash
pip install -r requirements.txt
cd src
python train.py       # downloads the data, five runs, about 30 minutes on two CPU cores
python evaluate.py
python tamper.py
python leak.py
python more.py        # history length, speed of detection, size of the calibration set
python figures.py
python site_data.py   # writes docs/data.json for the demo
```

## Data

State Grid Corporation of China, published by Z. Zheng et al., "Wide and Deep Convolutional Neural Networks for Electricity-Theft Detection to Secure Smart Grids," IEEE Transactions on Industrial Informatics, 2018: https://github.com/henryRDlab/ElectricityTheftDetection. The demo page contains the curves of 32 homes from this data, without customer numbers.
