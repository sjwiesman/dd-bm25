use differential_dataflow::input::Input;
use differential_dataflow::operators::arrange::Arrange;
use serde_json::json;
use timely::dataflow::operators::{Inspect, Probe};

use dd_bm25::{Bm25Batcher, Bm25Builder, Bm25Search, Bm25Spine, Query};

fn sample_orders() -> Vec<String> {
    vec![
        json!({
            "order_id": "ORD-12345",
            "customer": {
                "id": "CUST-001",
                "name": "Alice Johnson",
                "email": "alice@example.com",
                "address": {
                    "street": "123 Main St",
                    "city": "San Francisco",
                    "state": "CA",
                    "zip": "94102"
                }
            },
            "items": [
                {
                    "sku": "BOOK-RUST-001",
                    "name": "The Rust Programming Language",
                    "quantity": 2,
                    "price": 49.99
                }
            ],
            "shipping": {
                "method": "express",
                "instructions": "Leave at door"
            },
            "notes": "Gift wrap requested"
        }),
        json!({
            "order_id": "ORD-12346",
            "customer": {
                "id": "CUST-002",
                "name": "Bob Smith",
                "email": "bob@example.com",
                "address": {
                    "street": "456 Oak Ave",
                    "city": "Seattle",
                    "state": "WA",
                    "zip": "98101"
                }
            },
            "items": [
                {
                    "sku": "ELEC-LAPTOP-001",
                    "name": "ThinkPad X1 Carbon",
                    "quantity": 1,
                    "price": 1499.00
                },
                {
                    "sku": "ELEC-MOUSE-001",
                    "name": "Wireless Ergonomic Mouse",
                    "quantity": 1,
                    "price": 79.99
                }
            ],
            "shipping": {
                "method": "standard",
                "instructions": "Signature required"
            },
            "notes": "Business purchase"
        }),
        json!({
            "order_id": "ORD-12347",
            "customer": {
                "id": "CUST-003",
                "name": "Carol Davis",
                "email": "carol@example.com",
                "address": {
                    "street": "789 Pine Rd",
                    "city": "Austin",
                    "state": "TX",
                    "zip": "73301"
                }
            },
            "items": [
                {
                    "sku": "BOOK-PYTHON-001",
                    "name": "Python Data Science Handbook",
                    "quantity": 1,
                    "price": 59.99
                }
            ],
            "shipping": {
                "method": "express",
                "instructions": "Leave with neighbor if not home"
            },
            "notes": "Rush delivery requested"
        }),
        json!({
            "order_id": "ORD-12348",
            "customer": {
                "id": "CUST-004",
                "name": "David Chen",
                "email": "david@example.com",
                "address": {
                    "street": "321 Elm St",
                    "city": "Portland",
                    "state": "OR",
                    "zip": "97201"
                }
            },
            "items": [
                {
                    "sku": "COFFEE-BEANS-001",
                    "name": "Ethiopian Yirgacheffe Coffee Beans",
                    "quantity": 3,
                    "price": 18.99
                },
                {
                    "sku": "COFFEE-GRINDER-001",
                    "name": "Burr Coffee Grinder",
                    "quantity": 1,
                    "price": 149.99
                }
            ],
            "shipping": {
                "method": "standard",
                "instructions": "Leave at back door"
            },
            "notes": "Fragile items"
        }),
        json!({
            "order_id": "ORD-12349",
            "customer": {
                "id": "CUST-005",
                "name": "Emma Wilson",
                "email": "emma@example.com",
                "address": {
                    "street": "654 Maple Dr",
                    "city": "Denver",
                    "state": "CO",
                    "zip": "80201"
                }
            },
            "items": [
                {
                    "sku": "BOOK-GO-001",
                    "name": "The Go Programming Language",
                    "quantity": 1,
                    "price": 44.99
                },
                {
                    "sku": "BOOK-RUST-001",
                    "name": "The Rust Programming Language",
                    "quantity": 1,
                    "price": 49.99
                }
            ],
            "shipping": {
                "method": "express",
                "instructions": "Ring doorbell"
            },
            "notes": "Learning systems programming"
        }),
        json!({
            "order_id": "ORD-12350",
            "customer": {
                "id": "CUST-006",
                "name": "Frank Miller",
                "email": "frank@example.com",
                "address": {
                    "street": "987 Cedar Ln",
                    "city": "Chicago",
                    "state": "IL",
                    "zip": "60601"
                }
            },
            "items": [
                {
                    "sku": "ELEC-MONITOR-001",
                    "name": "Ultra-wide Curved Monitor",
                    "quantity": 2,
                    "price": 599.99
                }
            ],
            "shipping": {
                "method": "freight",
                "instructions": "Call before delivery"
            },
            "notes": "Home office setup"
        }),
        json!({
            "order_id": "ORD-12351",
            "customer": {
                "id": "CUST-007",
                "name": "Grace Lee",
                "email": "grace@example.com",
                "address": {
                    "street": "147 Birch Way",
                    "city": "Boston",
                    "state": "MA",
                    "zip": "02101"
                }
            },
            "items": [
                {
                    "sku": "BOOK-ML-001",
                    "name": "Machine Learning with Python",
                    "quantity": 1,
                    "price": 54.99
                },
                {
                    "sku": "BOOK-STATS-001",
                    "name": "Statistics for Data Science",
                    "quantity": 1,
                    "price": 39.99
                }
            ],
            "shipping": {
                "method": "standard",
                "instructions": "Leave in mailroom"
            },
            "notes": "Graduate student discount applied"
        }),
        json!({
            "order_id": "ORD-12352",
            "customer": {
                "id": "CUST-008",
                "name": "Henry Brown",
                "email": "henry@example.com",
                "address": {
                    "street": "258 Willow St",
                    "city": "Miami",
                    "state": "FL",
                    "zip": "33101"
                }
            },
            "items": [
                {
                    "sku": "OUTDOOR-TENT-001",
                    "name": "Four Season Camping Tent",
                    "quantity": 1,
                    "price": 299.99
                },
                {
                    "sku": "OUTDOOR-BAG-001",
                    "name": "Sleeping Bag Zero Degree",
                    "quantity": 2,
                    "price": 89.99
                }
            ],
            "shipping": {
                "method": "standard",
                "instructions": "Weekend delivery preferred"
            },
            "notes": "Camping trip next month"
        }),
        json!({
            "order_id": "ORD-12353",
            "customer": {
                "id": "CUST-009",
                "name": "Iris Thompson",
                "email": "iris@example.com",
                "address": {
                    "street": "369 Spruce Ave",
                    "city": "Phoenix",
                    "state": "AZ",
                    "zip": "85001"
                }
            },
            "items": [
                {
                    "sku": "KITCHEN-MIXER-001",
                    "name": "Professional Stand Mixer",
                    "quantity": 1,
                    "price": 449.99
                }
            ],
            "shipping": {
                "method": "express",
                "instructions": "Handle with care"
            },
            "notes": "Wedding registry item"
        }),
        json!({
            "order_id": "ORD-12354",
            "customer": {
                "id": "CUST-010",
                "name": "Jack Robinson",
                "email": "jack@example.com",
                "address": {
                    "street": "741 Aspen Ct",
                    "city": "New York",
                    "state": "NY",
                    "zip": "10001"
                }
            },
            "items": [
                {
                    "sku": "BOOK-JAVA-001",
                    "name": "Effective Java Third Edition",
                    "quantity": 1,
                    "price": 45.99
                },
                {
                    "sku": "BOOK-DESIGN-001",
                    "name": "Design Patterns Gang of Four",
                    "quantity": 1,
                    "price": 54.99
                },
                {
                    "sku": "BOOK-CLEAN-001",
                    "name": "Clean Code",
                    "quantity": 1,
                    "price": 39.99
                }
            ],
            "shipping": {
                "method": "standard",
                "instructions": "Doorman building"
            },
            "notes": "Professional development books"
        }),
        json!({
            "order_id": "ORD-12355",
            "customer": {
                "id": "CUST-011",
                "name": "Karen White",
                "email": "karen@example.com",
                "address": {
                    "street": "852 Redwood Blvd",
                    "city": "Los Angeles",
                    "state": "CA",
                    "zip": "90001"
                }
            },
            "items": [
                {
                    "sku": "FITNESS-BIKE-001",
                    "name": "Indoor Cycling Bike",
                    "quantity": 1,
                    "price": 799.99
                },
                {
                    "sku": "FITNESS-MAT-001",
                    "name": "Yoga Mat Premium",
                    "quantity": 1,
                    "price": 49.99
                }
            ],
            "shipping": {
                "method": "freight",
                "instructions": "Garage delivery"
            },
            "notes": "New year fitness goals"
        }),
        json!({
            "order_id": "ORD-12356",
            "customer": {
                "id": "CUST-012",
                "name": "Leo Martinez",
                "email": "leo@example.com",
                "address": {
                    "street": "963 Sequoia Dr",
                    "city": "San Diego",
                    "state": "CA",
                    "zip": "92101"
                }
            },
            "items": [
                {
                    "sku": "MUSIC-GUITAR-001",
                    "name": "Acoustic Guitar Starter Kit",
                    "quantity": 1,
                    "price": 199.99
                },
                {
                    "sku": "MUSIC-STAND-001",
                    "name": "Folding Music Stand",
                    "quantity": 1,
                    "price": 29.99
                }
            ],
            "shipping": {
                "method": "express",
                "instructions": "Fragile musical instrument"
            },
            "notes": "Learning guitar"
        }),
    ]
    .into_iter()
    .map(|v| v.to_string())
    .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: {} <query_json>", args[0]);
        std::process::exit(1);
    }
    let query: Query = serde_json::from_str(&args[1]).expect("invalid query JSON");

    let timely_args = std::iter::once(args[0].clone()).chain(args[2..].iter().cloned());
    timely::execute_from_args(timely_args, move |worker| {
        let probe = timely::dataflow::operators::probe::Handle::new();

        let mut input = worker.dataflow::<u64, _, _>(|scope| {
            let (handle, collection) = scope.new_collection::<(String, ()), isize>();

            let arranged = collection.arrange::<
                Bm25Batcher<String, (), u64, isize>,
                Bm25Builder<String, (), u64, isize>,
                Bm25Spine<String, (), u64, isize>,
            >();

            let results = arranged.bm25_search(&query);

            results.inner.inspect(|((key, _val, score), _time, diff)| {
                println!("  Match: score={:.4}, diff={}, doc={}", score.0, diff, key);
            });

            arranged.stream.probe_with(&probe);
            handle
        });

        let orders = sample_orders();
        let mut time: u64 = 0;
        let mut inserted: Vec<String> = Vec::new();
        let batch_size = 4;
        let mut order_index = 0;

        println!("Starting insert/retract loop (Ctrl+C to stop)...\n");
        println!("\nSearch results for query: {:?}", query);

        loop {
            // Insert a batch of orders
            for _ in 0..batch_size {
                let order = &orders[order_index % orders.len()];
                input.insert((order.clone(), ()));
                inserted.push(order.clone());
                order_index += 1;
            }

            time += 1;
            input.advance_to(time);
            input.flush();
            worker.step_while(|| probe.less_than(&time));

            // Retract some older orders if we have enough
            if inserted.len() > 8 {
                time += 1;
                for _ in 0..2 {
                    if let Some(order) = inserted.first().cloned() {
                        input.remove((order.clone(), ()));
                        inserted.remove(0);
                    }
                }

                input.advance_to(time);
                input.flush();
                worker.step_while(|| probe.less_than(&time));
            }

            // Small delay to make output readable
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    })
    .unwrap();
}
