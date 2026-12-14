# Prédire les clients qui vont racheter dans les 90 jours

Un e-commerce veut savoir, chaque mois, quels clients vont repasser commande dans les 90 jours, pour cibler ses relances. Ce projet entraîne le modèle sur de vraies transactions, l'évalue sur une période qu'il n'a jamais vue, le sert par une API et vérifie chaque mois la dérive des données.

Données : [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) (UCI, CC BY 4.0), 1 067 371 lignes de factures d'un e-commerce britannique de décembre 2009 à décembre 2011. Après nettoyage : 794 165 lignes, 5 875 clients identifiés.

## Résultats

Test au 1er septembre 2011 (5 224 clients, 42,8 % rachètent dans les 90 jours) :

| Modèle | ROC AUC | PR AUC | Brier | Précision du top 20 % |
|---|---:|---:|---:|---:|
| Règle de récence (sans modèle) | 0,760 | 0,671 | 0,234 | 73,9 % |
| Régression logistique (retenue) | 0,801 | 0,771 | 0,186 | 83,4 % |
| Gradient boosting | 0,798 | 0,774 | 0,188 | 85,0 % |

Le modèle est choisi sur la validation au 1er mars 2011 (PR AUC 0,714 contre 0,693 pour le gradient boosting), puis réentraîné et évalué une seule fois sur le test. Sur ces douze variables, le gradient boosting n'apporte rien de plus qu'une régression logistique sur des variables passées au logarithme. Si l'équipe relance les 20 % de clients les mieux notés, 83 % d'entre eux rachètent, contre 43 % en moyenne.

Limite constatée : au 1er septembre, le modèle prédit 34 % de rachat en moyenne alors que 43 % des clients rachètent ([calibration](reports/calibration_test.png)). La période qui suit précède Noël et aucune variable ne décrit la saison. Le classement reste bon, mais les probabilités doivent être recalibrées avant de s'en servir comme des chiffres.

## Méthode

- **Pas de fuite temporelle.** Pour une date de coupure, les variables n'utilisent que les achats d'avant ; la cible regarde les 90 jours suivants. Un test vérifie que les variables ne changent pas quand on retire tout ce qui suit la coupure.
- **Découpage dans le temps.** Entraînement sur les coupures mensuelles d'avril à décembre 2010, validation en mars 2011, réentraînement jusqu'à juin 2011, test en septembre 2011. Les fenêtres de 90 jours ne se chevauchent pas entre ces blocs.
- **Variables** : récence, ancienneté, nombre de commandes (total, 90 jours, 365 jours), chiffre d'affaires, panier moyen, nombre de produits, taux de retour, écart moyen entre commandes, client britannique ou non.
- **Métriques** : ROC AUC et PR AUC pour le classement, score de Brier pour les probabilités, précision du top 20 % pour la décision métier.

## Suivi en production

`monitor.py` recalcule chaque mois les performances et l'indice de stabilité (PSI) de chaque variable par rapport aux données d'entraînement :

| Coupure | ROC AUC | Taux de rachat | PSI max |
|---|---:|---:|---|
| 2011-07-01 | 0,819 | 34,1 % | 0,99 (ancienneté) |
| 2011-08-01 | 0,815 | 37,6 % | 1,13 (ancienneté) |
| 2011-09-01 | 0,801 | 42,8 % | 1,31 (ancienneté) |

L'alerte se déclenche tous les mois, sur l'ancienneté et la récence. La cause est connue : l'historique commence en décembre 2009, donc ces durées s'allongent mécaniquement avec le temps. La performance ne baisse pas, mais l'alerte montre que ces deux variables devraient être plafonnées avant une vraie mise en service.

## Lancer

```bash
pip install -e ".[dev]"
# placer online_retail_II.xlsx dans data/raw/
python -m repurchase.train      # compare les modèles, écrit models/ et reports/
python -m repurchase.monitor    # performances et dérive mois par mois
uvicorn repurchase.serve:app    # POST /predict, GET /health
pytest                          # 10 tests, lancés aussi par GitHub Actions
```

Le modèle entraîné est versionné dans `models/` avec ses métadonnées (dates de coupure, empreinte des données, métriques). Un `Dockerfile` est fourni pour l'API. Ce système note des clients pour du marketing : au sens de l'AI Act, c'est un usage à risque minimal, mais les scores restent des données personnelles soumises au RGPD.
