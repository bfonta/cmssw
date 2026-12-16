import FWCore.ParameterSet.Config as cms

from Validation.HGCalValidation.barrelValidator_cfi import barrelValidator as _barrelValidator
from Validation.HGCalValidation.HLT_TICLIterLabels_cff import hltTiclBarrelIterLabelsPSet
from SimCalorimetry.HGCalAssociatorProducers.hltLCToCPAssociation_cfi import hltBarrelLayerClusterCaloParticleAssociation
from SimCalorimetry.HGCalAssociatorProducers.hltLCToSCAssociation_cfi import hltBarrelLayerClusterSimClusterAssociation

# The associations of each barrel trackster collection with the barrel sim tracksters, both ways
_hltSimTrackstersBarrel = ['hltTiclSimTrackstersBarrel', 'hltTiclSimTrackstersBarrelfromCPs']
def _associators(producer):
    return [cms.InputTag(producer, instance)
            for label in hltTiclBarrelIterLabelsPSet.labels
            for sim in _hltSimTrackstersBarrel
            for instance in (f'{label}To{sim}', f'{sim}To{label}')]

hltBarrelValidator = _barrelValidator.clone(
    ticlGeom = cms.ESInputTag('', 'hlt'),
    lclTag = 'hltMergeLayerClusters',
    hits = 'hltRecHitMapProducer:RefProdVectorPFRecHitCollection',
    rechitmapTag = 'hltRecHitMapProducer:barrelRecHitMap',
    associator = ['hltBarrelLayerClusterCaloParticleAssociation',],
    associatorSim = ['hltBarrelLayerClusterSimClusterAssociation',],
    doTrackstersPlots = True,
    label_tst = [cms.InputTag(label) for label in hltTiclBarrelIterLabelsPSet.labels],
    label_simTS = cms.InputTag('hltTiclSimTrackstersBarrel'),
    label_simTSFromCP = cms.InputTag('hltTiclSimTrackstersBarrel', 'fromCPs'),
    simTrackstersMap = cms.InputTag('hltTiclSimTrackstersBarrel'),
    allTracksterTracksterAssociatorsLabels = _associators('hltAllBarrelTrackstersToSimTrackstersAssociationsByLCs'),
    allTracksterTracksterByHitsAssociatorsLabels = _associators('hltAllBarrelTrackstersToSimTrackstersAssociationsByHits'),
    dirName = 'HLT/BarrelCalorimeters/BarrelValidator/'
)
