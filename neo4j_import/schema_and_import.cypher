// PuttruNet — Neo4j 5.x Schema & Bulk Import Cypher Script
CREATE CONSTRAINT formulation_id_unique IF NOT EXISTS FOR (f:Formulation) REQUIRE f.formulation_id IS UNIQUE;
CREATE CONSTRAINT plant_id_unique IF NOT EXISTS FOR (p:Plant) REQUIRE p.plant_id IS UNIQUE;
CREATE CONSTRAINT phy_id_unique IF NOT EXISTS FOR (c:Phytochemical) REQUIRE c.imppat_phy_id IS UNIQUE;
CREATE CONSTRAINT target_symbol_unique IF NOT EXISTS FOR (t:ProteinTarget) REQUIRE t.hgnc_symbol IS UNIQUE;

LOAD CSV WITH HEADERS FROM 'file:///nodes_plants.csv' AS row
MERGE (p:Plant {plant_id: row.plant_id})
SET p.scientific_name = row.scientific_name,
    p.family = row.family,
    p.n_phytochemicals = toInteger(row.n_phytochemicals),
    p.cancer_indicated_strict = (row.cancer_indicated_strict = 'True'),
    p.cancer_indicated_broad = (row.cancer_indicated_broad = 'True'),
    p.pubmed_total_count = CASE WHEN row.pubmed_total_count = '' THEN null ELSE toInteger(row.pubmed_total_count) END,
    p.pubmed_count_is_live = (row.pubmed_count_is_live = 'True'),
    p.imppat_reference_count = CASE WHEN row.imppat_reference_count = '' THEN null ELSE toInteger(row.imppat_reference_count) END,
    p.schedule_e1_severity = row.schedule_e1_severity,
    p.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_phytochemicals.csv' AS row
MERGE (c:Phytochemical {imppat_phy_id: row.imppat_phy_id})
SET c.chemical_name = row.chemical_name,
    c.inchikey = row.inchikey,
    c.canonical_smiles = row.canonical_smiles,
    c.mw = toFloat(row.mw),
    c.qed = toFloat(row.qed),
    c.npact_active_10um = (row.npact_active_10um = 'True'),
    c.gnn_prob_active = toFloat(row.gnn_prob_active),
    c.max_tanimoto_ad = toFloat(row.max_tanimoto_ad),
    c.cyp3a4_prob = toFloat(row.cyp3a4_prob),
    c.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_targets.csv' AS row
MERGE (t:ProteinTarget {hgnc_symbol: row.hgnc_symbol})
SET t.ensembl_id = row.ensembl_id,
    t.entrez_id = row.entrez_id,
    t.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///nodes_formulations.csv' AS row
MERGE (f:Formulation {formulation_id: row.formulation_id})
SET f.canonical_name = row.canonical_name,
    f.dosage_category = row.dosage_category,
    f.cancer_indicated_strict = (row.cancer_indicated_strict = 'True'),
    f.cancer_indicated_broad = (row.cancer_indicated_broad = 'True'),
    f.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///edges_formulation_ingredient.csv' AS row
MATCH (f:Formulation {formulation_id: row.formulation_id})
MATCH (p:Plant {plant_id: row.imppat_plant_id})
MERGE (f)-[r:CONTAINS_PLANT {part_used: coalesce(row.standardised_part, 'unspecified')}]->(p)
SET r.confidence_score = toFloat(row.confidence_score),
    r.authority_source = row.authority_source,
    r.provenance = row.provenance,
    r.is_ambiguous = (row.is_ambiguous = 'True');

LOAD CSV WITH HEADERS FROM 'file:///edges_plant_phytochemical.csv' AS row
MATCH (p:Plant {plant_id: row.Plant_identifier})
MATCH (c:Phytochemical {imppat_phy_id: row.IMPPAT_Phytochemical_identifier})
MERGE (p)-[r:PRODUCES {plant_part: row.plant_part_std}]->(c)
SET r.provenance = row.provenance;

LOAD CSV WITH HEADERS FROM 'file:///edges_phytochemical_target.csv' AS row
MATCH (c:Phytochemical {imppat_phy_id: row.IMPPAT_Phytochemical_identifier})
MATCH (t:ProteinTarget {hgnc_symbol: row.HGNC_Symbol})
MERGE (c)-[r:TARGETS_PROTEIN]->(t)
SET r.evidence_source = row.Source,
    r.provenance = row.provenance;
