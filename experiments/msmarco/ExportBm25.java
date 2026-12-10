import io.anserini.analysis.AnalyzerUtils;
import io.anserini.analysis.DefaultEnglishAnalyzer;
import io.anserini.index.Constants;
import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.MultiDocValues;
import org.apache.lucene.index.MultiTerms;
import org.apache.lucene.index.PostingsEnum;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.TermStatistics;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.util.BytesRef;

import java.io.BufferedOutputStream;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.Collectors;

public class ExportBm25 {
    private record QueryTerm(String token, long frequency) {}

    public static void main(String[] args) throws Exception {
        var index = Path.of(args[0]);
        var topics = Files.readAllLines(Path.of(args[1]));
        var similarity = new BM25Similarity(Float.parseFloat(args[2]), Float.parseFloat(args[3]));
        var queryTerms = new LinkedHashMap<QueryTerm, Integer>();
        String field = Constants.CONTENTS;

        try (var directory = FSDirectory.open(index);
             var reader = DirectoryReader.open(directory);
             var analyzer = DefaultEnglishAnalyzer.newDefaultInstance();
             var output = new DataOutputStream(
                 new BufferedOutputStream(Files.newOutputStream(Path.of(args[4]))))) {
            if (reader.hasDeletions()) {
                throw new IllegalArgumentException("Expected an index without deletions.");
            }

            var ids = MultiDocValues.getBinaryValues(reader, Constants.ID);
            var norms = MultiDocValues.getNormValues(reader, field);
            var docNorms = new long[reader.maxDoc()];
            output.writeInt(reader.maxDoc());
            for (int row = 0; row < reader.maxDoc(); row++) {
                if (!ids.advanceExact(row)) {
                    throw new IllegalStateException("Missing passage ID in the index.");
                }
                output.writeInt(Integer.parseInt(ids.binaryValue().utf8ToString()));
                if (norms.advanceExact(row)) {
                    docNorms[row] = norms.longValue();
                }
            }

            output.writeInt(topics.size());
            for (var topic : topics) {
                var columns = topic.split("\\t", 2);
                var counts = AnalyzerUtils.analyze(analyzer, columns[1].strip()).stream()
                    .collect(Collectors.groupingBy(Function.identity(), Collectors.counting()));
                output.writeInt(Integer.parseInt(columns[0].strip()));
                output.writeInt(counts.size());
                for (Map.Entry<String, Long> entry : counts.entrySet()) {
                    var term = new QueryTerm(entry.getKey(), entry.getValue());
                    output.writeInt(queryTerms.computeIfAbsent(term, key -> queryTerms.size()));
                }
            }

            var statistics = new IndexSearcher(reader).collectionStatistics(field);
            var terms = MultiTerms.getTerms(reader, field).iterator();
            PostingsEnum postings = null;
            output.writeInt(queryTerms.size());
            for (var queryTerm : queryTerms.keySet()) {
                var token = new BytesRef(queryTerm.token());
                if (!terms.seekExact(token)) {
                    output.writeInt(0);
                    continue;
                }
                int count = terms.docFreq();
                var termStats = new TermStatistics(token, count, terms.totalTermFreq());
                var scorer = similarity.scorer((float) queryTerm.frequency(), statistics, termStats);
                postings = terms.postings(postings, PostingsEnum.FREQS);
                output.writeInt(count);
                for (int row = postings.nextDoc(); row != PostingsEnum.NO_MORE_DOCS;
                     row = postings.nextDoc()) {
                    output.writeInt(row);
                    output.writeFloat(scorer.score(postings.freq(), docNorms[row]));
                }
            }
        }
    }
}
