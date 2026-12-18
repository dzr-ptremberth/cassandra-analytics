/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

package org.apache.cassandra.spark.bulkwriter;

import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import org.apache.cassandra.spark.data.BridgeUdtValue;
import org.apache.spark.HashPartitioner;
import org.apache.spark.SparkConf;
import org.apache.spark.api.java.JavaPairRDD;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import scala.Tuple2;

import static org.assertj.core.api.Assertions.assertThat;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.when;

/**
 * Rows go through {@link PackedRows} with the serializer a bulk write job normally configures (Kryo, reference tracking),
 * and must come back equal, with the same keys, in the order the shuffle sorts them.
 */
public class PackedRowsTest
{
    private static final int UDT_ELEMENTS = 40;
    // read by the task closures below, which run in this JVM (local master) and so must not capture a mock
    private static Tokenizer tokenizer;
    private static JavaSparkContext sparkContext;

    @BeforeAll
    static void setUp()
    {
        tokenizer = mock(Tokenizer.class);
        // the first column is the id: it is both the token and the partition key
        when(tokenizer.getDecoratedKey(any(Object[].class))).thenAnswer(invocation -> {
            int id = (Integer) ((Object[]) invocation.getArgument(0))[0];
            return new DecoratedKey(BigInteger.valueOf(id), ByteBuffer.allocate(4).putInt(0, id));
        });
        SparkConf conf = new SparkConf().setMaster("local[2]")
                                        .setAppName("PackedRowsTest")
                                        .set("spark.ui.enabled", "false")
                                        .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
                                        .set("spark.kryo.referenceTracking", "true");
        sparkContext = new JavaSparkContext(conf);
    }

    @AfterAll
    static void tearDown()
    {
        if (sparkContext != null)
        {
            sparkContext.stop();
        }
    }

    @Test
    void testPackAndUnpackKeepKeysAndRows()
    {
        List<Object[]> rows = rows(0, 5);

        List<Tuple2<DecoratedKey, byte[]>> packed = new ArrayList<>();
        PackedRows.pack(rows.iterator(), tokenizer).forEachRemaining(packed::add);
        assertThat(packed).hasSize(rows.size());
        for (int i = 0; i < rows.size(); i++)
        {
            assertThat(packed.get(i)._1()).isEqualTo(tokenizer.getDecoratedKey(rows.get(i)));
            assertThat(packed.get(i)._2()).isNotEmpty();
        }

        List<Tuple2<DecoratedKey, Object[]>> unpacked = new ArrayList<>();
        PackedRows.unpack(packed.iterator()).forEachRemaining(unpacked::add);
        assertThat(unpacked).hasSize(rows.size());
        for (int i = 0; i < rows.size(); i++)
        {
            assertThat(unpacked.get(i)._1()).isEqualTo(packed.get(i)._1());
            assertThat(Arrays.deepEquals(unpacked.get(i)._2(), rows.get(i))).isTrue();
        }
    }

    @Test
    void testEmptyPartition()
    {
        Iterator<Tuple2<DecoratedKey, byte[]>> packed = PackedRows.pack(Collections.emptyIterator(), tokenizer);
        assertThat(packed.hasNext()).isFalse();
        assertThat(PackedRows.unpack(packed).hasNext()).isFalse();
    }

    @Test
    void testRowsComeBackSortedByTokenThroughTheShuffle()
    {
        List<Object[]> rows = rows(0, 60);
        // not in token order, to make the sort do work
        List<Object[]> shuffled = new ArrayList<>(rows);
        Collections.shuffle(shuffled, new java.util.Random(42));

        JavaRDD<Object[]> input = sparkContext.parallelize(shuffled, 4);
        JavaPairRDD<DecoratedKey, byte[]> sorted = input.mapPartitionsToPair(iterator -> PackedRows.pack(iterator, tokenizer))
                                                        .repartitionAndSortWithinPartitions(new HashPartitioner(1));
        List<Object[]> result = sorted.mapPartitions(iterator -> {
            List<Object[]> out = new ArrayList<>();
            PackedRows.unpack(iterator).forEachRemaining(entry -> out.add(entry._2()));
            return out.iterator();
        }).collect();

        assertThat(result).hasSameSizeAs(rows);
        for (int i = 0; i < rows.size(); i++)
        {
            assertThat(Arrays.deepEquals(result.get(i), rows.get(i))).as("row %d", i).isTrue();
        }
    }

    // rows in token order: id, a text column, and a list of UDT values sharing their field names, as normalize() builds them
    private static List<Object[]> rows(int firstId, int count)
    {
        List<Object[]> rows = new ArrayList<>();
        for (int id = firstId; id < firstId + count; id++)
        {
            List<BridgeUdtValue> udts = new ArrayList<>();
            for (int element = 0; element < UDT_ELEMENTS; element++)
            {
                Map<String, Object> fields = new LinkedHashMap<>();
                fields.put("track_id", (long) id * 1000 + element);
                fields.put("score", element / 3.0);
                fields.put("tag", "tag-" + (element % 5));
                fields.put("missing", null);
                udts.add(new BridgeUdtValue("track_stats", fields));
            }
            rows.add(new Object[]{ id, "user-" + id, udts });
        }
        return rows;
    }
}
