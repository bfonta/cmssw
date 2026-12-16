import FWCore.ParameterSet.Config as cms

from .hltMergeLayerClusters_cfi import hltMergeLayerClusters as _hltMergeLayerClusters, barrel_layerClusters as _barrelLayerClusters

# The barrel layer clusters are the extra ones of hltMergeLayerClusters (set by ticl_barrel), merged after those of the
# HGCAL SoA layer clusters: they must come first among the extra ones, EB then HB, as in the device merge
# hltBarrelSoAMergeLayerClusters. The modifiers of the process apply when this module is imported.
_extraLayerClusters = [tag if isinstance(tag, str) else tag.value() for tag in _hltMergeLayerClusters.extraLayerClusters]
assert not _extraLayerClusters or _extraLayerClusters[:len(_barrelLayerClusters)] == _barrelLayerClusters, \
    'hltMergeLayerClusters must merge the barrel layer clusters first among its extra layer clusters, EB then HB'

# Conversion to legacy tracksters. The indices of the barrel layer clusters are shifted by the number of the HGCAL ones,
# merged first in the order of hltMergeLayerClusters.
hltTiclTrackstersCLUEsteringBarrel = cms.EDProducer("HGCalTrackstersFromSoAProducer",
    originalMask = cms.InputTag("hltMergeLayerClusters", "InitialLayerClustersMask"),
    precedingLayerClusters = cms.VInputTag(*_hltMergeLayerClusters.layerClustersSoA.value()),
    src = cms.InputTag("hltTiclSoATrackstersBarrel")
)
