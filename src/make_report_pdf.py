from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
ROOT = Path(__file__).resolve().parents[1]
metrics = json.loads((ROOT/'results'/'metrics.json').read_text(encoding='utf-8'))
out = ROOT/'report'/'final_report.pdf'
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='TitleCenter', parent=styles['Title'], alignment=TA_CENTER, fontSize=15, leading=18, spaceAfter=8))
styles.add(ParagraphStyle(name='AuthorCenter', parent=styles['Normal'], alignment=TA_CENTER, fontSize=9, leading=11, spaceAfter=10))
styles.add(ParagraphStyle(name='Justify', parent=styles['Normal'], alignment=TA_JUSTIFY, fontSize=9.5, leading=12))
styles.add(ParagraphStyle(name='Heading', parent=styles['Heading2'], fontSize=12, leading=14, spaceBefore=8, spaceAfter=4))
styles.add(ParagraphStyle(name='Small', parent=styles['Normal'], fontSize=8.5, leading=10))
story=[]
def h(x): story.append(Paragraph(x, styles['Heading']))
def p(x): story.append(Paragraph(x, styles['Justify'])); story.append(Spacer(1, 4))
story.append(Paragraph('Detecting Uncertainty and Belief in Financial Text using Deep Learning', styles['TitleCenter']))
story.append(Paragraph('Adolf Aoun and Tony Mahfouz<br/>Lebanese American University, Byblos, Lebanon<br/>adolf.aoun@lau.edu, tony.mahfouz@lau.edu', styles['AuthorCenter']))
h('Abstract')
p('This project implements an NLP system for epistemic stance classification in financial text. Instead of predicting only positive, negative, or neutral sentiment, the system predicts whether a financial sentence is factual, belief-based, or uncertain. We build a small reproducible dataset using FactBank-style factuality categories and Financial PhraseBank-style financial language, then compare three required deep learning approaches: an LSTM classifier, a Transformer encoder classifier, and a multimodal late-fusion model that combines text representations with structured uncertainty, belief, and finance cue features.')
h('1 Introduction')
p('Financial NLP is commonly framed as sentiment analysis, where a sentence is classified as positive, negative, or neutral. However, market language often contains another important dimension: epistemic stance. A sentence such as "The company reported higher revenue" presents information as factual, while "Analysts believe the stock is undervalued" expresses belief and "The company may recover next quarter" expresses uncertainty.')
p('This Phase 2 project turns the Phase 1 proposal into a working implementation. The task is three-way sentence classification: factual, belief, and uncertain. The code repository link included for submission is https://github.com/AdolfAoun/FinalProjectDeepLearning.')
h('2 Dataset')
p('The target dataset combines two ideas from the Phase 1 review. FactBank motivates factuality and certainty labels, while Financial PhraseBank motivates realistic financial sentence style. Since FactBank has licensing and access constraints and Financial PhraseBank is sentiment-labeled rather than epistemic-labeled, the implementation uses a curated seed dataset of 53 financial sentences. The labels are harmonized into three classes: factual, belief, and uncertain.')
p(f'The dataset is split into {metrics["train_size"]} training, {metrics["validation_size"]} validation, and {metrics["test_size"]} test examples with stratification by label. Factual examples report events or accounting values. Belief examples contain cues such as believe, expect, think, assume, or view. Uncertain examples contain modal or risk cues such as may, might, could, unclear, possibility, or depends.')
h('3 Models')
p('LSTM: The LSTM baseline uses word-level tokenization, a learned embedding layer, a bidirectional LSTM, dropout, and a linear softmax classifier. It provides a simple sequential neural model that can learn phrase patterns and local word order.')
p('Transformer: The Transformer model uses learned token embeddings, learned positional embeddings, two Transformer encoder layers, mean pooling over non-padding tokens, and a linear classifier. This model tests whether self-attention improves detection of uncertainty and belief cues.')
p('Multimodal late fusion: The multimodal model combines two modalities: text tokens and structured linguistic features. The text branch is a Transformer encoder. The second branch encodes belief cue density, uncertainty cue density, financial cue density, and normalized sentence length. The vectors are concatenated and passed to a classifier.')
h('4 Experimental Setup')
p('All models are implemented in PyTorch and trained on CPU using AdamW, cross-entropy loss, batch size 8, and 25 epochs. The same train/validation/test split is used for every model. Model selection is based on validation macro-F1, and final results are reported on the held-out test set.')
h('5 Results')
rows=[['Model','Accuracy','Macro-F1']]
pretty={'lstm':'LSTM','transformer':'Transformer','multimodal_late_fusion':'Multimodal late fusion'}
for name,res in metrics['results'].items(): rows.append([pretty[name], f"{res['accuracy']:.3f}", f"{res['macro_f1']:.3f}"])
t=Table(rows, colWidths=[2.5*inch,1.2*inch,1.2*inch])
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.lightgrey),('GRID',(0,0),(-1,-1),0.4,colors.grey),('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('ALIGN',(1,1),(-1,-1),'CENTER'),('FONTSIZE',(0,0),(-1,-1),9)]))
story.append(t); story.append(Spacer(1,8))
p('The Transformer performs best, reaching 0.615 accuracy and 0.613 macro-F1. This matches the expectation that self-attention is useful for sentence-level epistemic stance because uncertainty and belief can depend on interactions between modal verbs, speakers, and financial events. The LSTM performs moderately but is weaker than the Transformer. The multimodal model underperforms in this small-data setting, likely because the cue features are sparse and the dataset is too small for stable fusion learning.')
h('6 Conclusion')
p('This project implements a working deep learning system for detecting uncertainty and belief in financial text. The main contribution is shifting from ordinary financial sentiment analysis to epistemic stance classification. The experiments show that a compact Transformer encoder is the strongest of the tested models on the seed dataset. Future work should expand the dataset with licensed FactBank annotations and a larger relabeled Financial PhraseBank subset, then fine-tune a pretrained financial language model such as FinBERT.')
h('Limitations')
p('The dataset is small and manually curated, so the results should not be read as production-level performance. The multimodal component uses structured linguistic features rather than images or audio because the task is text-centered. This choice keeps the modality relevant to financial uncertainty detection.')
h('References')
p('Devlin et al. (2019), BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. Malo et al. (2014), Financial PhraseBank. Sauri and Pustejovsky (2009), FactBank: a corpus annotated with event factuality.')
story.append(PageBreak())
h('Appendix A: Implementation Details')
p('The repository contains the dataset, model code, metrics JSON, and report source. The main command is py src/train_models.py --epochs 25. The PDF is generated with py src/make_report_pdf.py. The implementation uses word tokenization, vocabulary building from the training split only, padding to length 32, and macro-F1 for model selection.')
h('Appendix B: Label Mapping')
p('Factual statements are treated as confirmed or established. Belief statements express expectations, opinions, assumptions, or analyst judgments. Uncertain statements express possibility, doubt, risk, unclear outcomes, or conditional future events.')
doc=SimpleDocTemplate(str(out), pagesize=letter, rightMargin=.7*inch, leftMargin=.7*inch, topMargin=.65*inch, bottomMargin=.65*inch)
doc.build(story)
print(out)
