import FWCore.ParameterSet.Config as cms

from Validation.HGCalValidation.PostProcessorBarrel_cfi import postProcessorBarrellayerclusters, postProcessorBarrelTracksters, hltPostProcessorBarrelTracksters

barrelValidatorPostProcessor = cms.Sequence()
_barrelValidatorPostProcessor = barrelValidatorPostProcessor.copy()
_barrelValidatorPostProcessor += cms.Sequence(postProcessorBarrellayerclusters
                                              +postProcessorBarrelTracksters
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(barrelValidatorPostProcessor, _barrelValidatorPostProcessor)

# The HLT barrel tracksters
hltBarrelValidatorPostProcessor = cms.Sequence()
ticl_barrel.toReplaceWith(hltBarrelValidatorPostProcessor, cms.Sequence(hltPostProcessorBarrelTracksters))
