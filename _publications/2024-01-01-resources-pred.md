---
title: "Resources Misallocation and Predictive Policing: A Data Generation Process"
collection: publications
category: predpol
status: 'Work in progress'
date: 2024-01-01
excerpt: 'Place-based predictive policing learns from crime data that partly depend on where officers were sent: crimes observed by the police rise with patrol presence, while complaints are, in principle, independent of it. This paper models the feedback loop between police allocation, observed crime, and complaints, and derives the conditions under which an area with less crime ends up observing more of it, and receiving more patrols. Depending on the initial distribution of crime and reporting rates, the system can be "designed to fail", whether allocation relies on simple or machine-learning predictions.'
citation: 'Tissandier Gaspard. (2024). Resources Misallocation and Predictive Policing: A Data Generation Process'
---

## Abstract

The use of Machine Learning and Deep Learning methods in data-driven policy making, such as predictive policing, has surged in recent years. This paper explores the connection between misallocation of police resources and the replication in prediction errors due to non-representative data. The study presents a framework where a policy maker allocates police resources to minimize crime in a jurisdiction using predictive models, and addresses two key questions: how misallocation errors in resource allocation can replicate as prediction errors and how to estimate the replication factor between these errors when no closed form expression exists. The paper demonstrates that over-policing in an area amplifies misallocation errors in predictions, creating a feedback loop. In cases involving non-trivial pre-dictive methods, the paper highlights an errors replication pipeline, allowing empirical estimation of the replication factor. The methodology is applied to predict crime levels in New York City.
