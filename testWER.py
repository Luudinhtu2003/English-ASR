from evaluation import wer

pred = "How are you today"
truth = "Ho are yo to do dmasdmndnsmadnmsadnasmdnm"

wert = wer(truth, pred)
print(wert)