import FWCore.ParameterSet.Config as cms

from ..modules.hltHbhereco_cfi import *
from ..modules.hltHfprereco_cfi import *
from ..modules.hltHfreco_cfi import *
from ..modules.hltHoreco_cfi import *
from ..modules.hltHcalDigisSoA_cfi import *
from ..modules.hltHbheRecoSoA_cfi import *
from Configuration.ProcessModifiers.alpaka_cff import alpaka
from Configuration.ProcessModifiers.alpakaValidationHLT_cff import alpakaValidationHLT

HLTDoLocalHcalSequence = cms.Sequence(hltHbhereco+hltHoreco+hltHfprereco+hltHfreco)

_HLTDoLocalHcalSequence_heterogeneous = cms.Sequence(hltHcalDigisSoA+hltHbheRecoSoA+hltHbhereco+hltHoreco+hltHfprereco+hltHfreco)
alpaka.toReplaceWith(HLTDoLocalHcalSequence, _HLTDoLocalHcalSequence_heterogeneous)

# Also run the 'SerialSync' (CPU) chain, to be compared with the default (GPU) one
_HLTDoLocalHcalSequence_heterogeneousGPUCPU = cms.Sequence(
        hltHcalDigisSoA+hltHbheRecoSoA+hltHbhereco+hltHoreco+hltHfprereco+hltHfreco+
        hltHcalDigisSoASerialSync+hltHbheRecoSoASerialSync+hltHbherecoSerialSync)
(alpaka & alpakaValidationHLT).toReplaceWith(HLTDoLocalHcalSequence, _HLTDoLocalHcalSequence_heterogeneousGPUCPU)
