# Enhanced Search Strategies for High Utility Itemset Discovery in Large Datasets

## Overview
This project presents an enhanced implementation for discovering **High Utility Itemsets (HUIs)** from large transactional datasets. The goal is to explore efficient search strategies and evaluate their effectiveness in identifying high utility itemsets efficiently.

The implementation is inspired by and extends the methodology described in the research paper:

**"An Efficient Search Space Exploration Technique for High Utility Itemset Mining."**

This repository provides an independent experimental implementation developed for **academic and research purposes**.

---

## Objective
- Explore efficient techniques for High Utility Itemset Mining (HUIM) in large transactional datasets.  
- Improve search space exploration and reduce computational cost of utility list join operations.  
- Discover high utility itemsets that reflect significant profit or importance in transactional data.

---

## Methodology (Summary)
1. **Initial Scan** – Compute Transaction Weighted Utility (TWU) and support count; prune items below MinUtil.  
2. **Transaction Revision** – Remove unpromising items; reorder remaining items in Support Count Ascending Order (SCAO); construct revised database.  
3. **Item Dictionary** – For each item, compute `iutil` and `rutil`; store in utility dictionary keyed by transaction ID.  
4. **High-Utility Itemset Mining** – Expand itemsets recursively in SCAO order; output HUIs if `iutil ≥ MinUtil`; prune otherwise.  
5. **Efficiency** – TILUC-based joins reduce computational cost compared to standard SCAO method.  
6. **Termination** – Stop when no further itemset expansions are possible.

---

## Dataset
The dataset used in this project was obtained from Kaggle.

**Dataset Name:** Online Shop Business Dataset  
**Dataset Source:** Kaggle  
**Dataset Link:** [Kaggle Dataset](http://kaggle.com/datasets/gabrielramos87/an-online-shop-business)  

The dataset belongs to the original creators on Kaggle.  
This repository does **not claim ownership of the dataset**. Users should follow the dataset license and Kaggle usage policies.

---

## Research Reference
**Paper Title:** An Efficient Search Space Exploration Technique for High Utility Itemset Mining  
**Link:** [ScienceDirect Paper](https://www.sciencedirect.com/science/article/pii/S1877050923000741)  

This project implements an independent adaptation and enhancement of the concepts proposed in the paper.

---

## Project Structure
