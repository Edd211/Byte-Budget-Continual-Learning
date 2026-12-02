from models.autoencoder import Autoencoder
from memory.buffer import MemoryBuffer
from memory.selection import RandomSelection, HerdingSelection

class ReplayIntegration:
    def __init__(self, compressor, buffer):
        self.compressor = compressor
        self.buffer = buffer

    def computeClassMeans(self, codes, labels):
        means = {}
        uniqueClasses = set(labels)
        for c in uniqueClasses:
            cCodes = [codes[i] for i, l in enumerate(labels) if l == c]
            means[c] = sum(cCodes) / len(cCodes)
        return means

    def store(self, images, labels):
        #encode here
        codes = self.compressor.encode(images)

        #this is in case herding selection is used
        classMeans = self.computeClassMeans(codes, labels)
        self.buffer.updateClassMeans(classMeans)

        #add to buffer
        for code, label in zip(codes, labels):
            self.buffer.add(code, label)

    def replay(self, n):
        if len(self.buffer.codes) == 0:
            return None, None

        n = min(n, len(self.buffer.codes))
        #get back the codes and labels
        codes, labels = self.buffer.retrieve(n)

        #decode here
        images = self.compressor.decode(codes)

        return images, labels

    def getStats(self):
        return {
            **self.buffer.getStats(),
            "replayable": len(self.buffer.codes) > 0
        }